"""gpuwm reads its native programs from ``gpuwm-native`` of exactly its own version.

Through 3.0.19 they were inside gpuwm's Linux and Windows wheels.  What has to
hold since: one ``pip install gpuwm`` brings them, an upgrade from 3.0.19 reads
the new ones, and an install where they are missing or of another version says
so and names the pip line, instead of running older programs.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import sys
import tomllib

import pytest

from gpuwm import bridge_assets, bridges, data_assets, native_package, rustwx

ROOT = Path(__file__).resolve().parents[1]
PROGRAM = bridges.executable_name("grib2_dump")
_REQUIRED_VERSION = data_assets._required_version


def _source_tree() -> None:
    if not (ROOT / "gpuwm-native" / "setup.py").is_file():
        pytest.skip("needs the source tree")


@pytest.fixture
def site(tmp_path, monkeypatch):
    """A pip install of gpuwm 9.9.9: no sources, nothing staged."""

    if bridge_assets.host_platform() is None:
        pytest.skip("no programs are published for this system")

    root = tmp_path / "site-packages"
    (root / "gpuwm").mkdir(parents=True)
    monkeypatch.setattr(native_package, "_ROOT", root)
    monkeypatch.setattr(bridges, "_package_parent", lambda: root)
    monkeypatch.setattr(bridges, "crate_dir", lambda: root / "tools" / "grib1_bridge")
    # The isobaric and obs-regrid libraries are looked for in the Rust workspace's own target first
    # (gpuwm.rustwx.crate_dir): in a checkout whose natives were built in place, as the public CPU job
    # builds them, those were found and nothing was refused.
    monkeypatch.setattr(rustwx, "crate_dir", lambda: root / "tools" / "rustwx")
    monkeypatch.setattr(bridges, "default_bridge_dir", lambda: tmp_path / "home" / "bridges")
    monkeypatch.setattr(bridges, "legacy_bridge_dir", lambda: tmp_path / "home" / "old")
    monkeypatch.setattr(data_assets, "_required_version", lambda name: "9.9.9")
    monkeypatch.setattr(native_package, "_pip_has_programs_for_this_system", lambda: True)
    for variable in (*bridges.BRIDGE_ENV.values(),
                     *(row.env_var for row in bridge_assets.BUNDLED_ARTIFACTS)):
        monkeypatch.delenv(variable, raising=False)
    # Only what this fixture installs is importable under the package's name.
    monkeypatch.delitem(sys.modules, "gpuwm_native", raising=False)
    # An editable gpuwm-native (the nightly job has one) is found by a hook of
    # its own and not through sys.path.
    monkeypatch.setattr(sys, "path", [str(root)])
    monkeypatch.setattr(sys, "meta_path", [
        finder for finder in sys.meta_path
        if not str(getattr(finder, "__module__", "")).startswith("__editable__")])
    native_package.installed.cache_clear()
    yield root
    native_package.installed.cache_clear()


def _install(site: Path, version: str, *, programs: bool = True) -> Path:
    package = site / "gpuwm_native"
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "VERSION").write_text(version + "\n", encoding="utf-8")
    if programs:
        (package / "bridges").mkdir()
        (package / "bridges" / "BUNDLE.json").write_text("{}", encoding="utf-8")
        (package / "bridges" / PROGRAM).write_bytes(b"program of " + version.encode())
    import importlib

    importlib.invalidate_caches()
    return package / "bridges"


def _command(text: str) -> str:
    return next(line.strip() for line in text.splitlines()
                if line.strip() and not line.lstrip().startswith("#"))


def test_the_installed_package_of_this_version_is_read(site):
    directory = _install(site, "9.9.9")
    assert bridges.packaged_bridge_dir() == directory
    assert native_package.installed().problem is None
    assert native_package.remedy(PROGRAM, "grib2_dump") is None


def test_a_missing_package_is_named_with_the_line_that_brings_it(site):
    assert not bridges.packaged_bridge_dir().exists()
    said = bridges.bridge_remedy("grib2_dump")
    assert "gpuwm-native is not installed" in said
    assert _command(said) == "pip install gpuwm-native==9.9.9"


def test_a_package_of_another_version_is_never_read(site):
    """Its programs start and answer, against arguments the Python of this version no longer passes."""

    other = _install(site, "9.9.8")
    packaged = bridges.packaged_bridge_dir()
    assert packaged != other and not packaged.exists()
    assert "9.9.9" in str(packaged), "a list of searched paths says which version was wanted"
    assert all(other not in candidate.parents for candidate in bridges.bridge_candidates("grib2_dump"))
    said = bridges.bridge_remedy("grib2_dump")
    assert "gpuwm-native 9.9.8 is installed" in said and "9.9.9" in said
    assert _command(said) == "pip install gpuwm-native==9.9.9"


def test_the_wheel_without_programs_is_named_on_a_system_that_has_them(site):
    _install(site, "9.9.9", programs=False)
    said = bridges.bridge_remedy("grib2_dump")
    assert "systems without prebuilt programs" in said
    assert _command(said) == "pip install --force-reinstall --no-deps gpuwm-native==9.9.9"


def test_a_program_lost_from_the_package_is_put_back(site):
    (_install(site, "9.9.9") / PROGRAM).unlink()
    said = bridges.bridge_remedy("grib2_dump")
    assert f"{PROGRAM} is missing from it" in said
    assert _command(said) == "pip install --force-reinstall --no-deps gpuwm-native==9.9.9"


@pytest.mark.parametrize("found, line", [
    (None, "pip install gpuwm-native==9.9.9"), ("9.9.8", "pip install gpuwm-native==9.9.9"),
    ("9.9.9", "pip install --force-reinstall --no-deps gpuwm-native==9.9.9")])
def test_a_renderer_that_does_not_answer_is_sent_to_the_package_this_gpuwm_asks_for(site, found, line):
    """THE BREAKAGE: the renderer of an older package lacked an option of this version, and the refusal said ``gpuwm setup``,
    which leaves the package as it is."""
    from gpuwm import offline_child_run

    if found:
        name = bridge_assets.artifact_filename(
            next(row for row in bridge_assets.wheel_artifacts() if row.name == "rw_wrfbatch"), bridge_assets.host_platform())
        (_install(site, found) / name).write_bytes(b"an older renderer")
        native_package.installed.cache_clear()
    assert native_package.program_command("rw_wrfbatch") == line
    said = offline_child_run.renderer_missing_remedy()
    assert f"Next: {line}, then repeat this command." in said and "gpuwm setup" not in said
    hint = bridges.replace_program_hint("rw_wrfbatch", "GPUWM_RW_WRFBATCH")
    assert line in hint and "cargo" not in hint, "a pip install has no tools/rustwx to build in"
    assert native_package.program_command("rw_hail") == "gpuwm fetch-bridges"


@pytest.mark.parametrize("version", [None, "9.9.8"])
def test_every_refusal_names_the_package_and_its_pip_line(site, version):
    """The render, reader and writer refusals, not only the decoders'."""

    if version is not None:
        _install(site, version)
        native_package.installed.cache_clear()
    from gpuwm import doctor, isobaric_bridge, obs_regrid_bridge, render
    from gpuwm.static import geog_stack

    line = "pip install gpuwm-native==9.9.9"
    said = [str(render._unresolvable_renderer_refusal("it is not built")),
            render.matplotlib_workaround_notice("matplotlib"),
            geog_stack.geog_unavailable_detail(),
            bridges.install_aware_one_line_hint("cargo", "tools/none", "rw_fetch"),
            bridges.install_aware_build_hint("cargo", "tools/none", "rw_fetch")]
    for resolve in (isobaric_bridge.resolve_isobaric_bridge,
                    obs_regrid_bridge.resolve_obsregrid_bridge):
        with pytest.raises(FileNotFoundError) as refused:
            resolve()
        said.append(str(refused.value))
    for text in said:
        assert line in text, text
        assert "fetch-bridges" not in text.split(line)[0], text
    assert "gpuwm-native" in said[0].split(line)[0]

    rows = doctor._with_the_package_line([
        doctor._native_package_check(),
        doctor.Check("a program", "missing", "gone",
                     bridges.artifact_remedy(env_var="X", filename=PROGRAM,
                                             subject="it", artifact="grib2_dump"),
                     action="gpuwm fetch-bridges"),
        doctor.Check("a tool it leaves out", "missing", "gone",
                     "gpuwm fetch-bridges --partial --artifact rw_hail",
                     action="gpuwm fetch-bridges --partial --artifact rw_hail")])
    assert [row.action for row in rows] == [
        line, line, "gpuwm fetch-bridges --partial --artifact rw_hail"]


def _old_reader(directory: Path) -> Path:
    """A reader that starts, answers ``--abi`` and has no ``dump_window_layer_v1``, as the one of 3.1.2."""
    from gpuwm import netcdf_bridge

    words = f"{netcdf_bridge.INVENTORY_SCHEMA} {netcdf_bridge.DUMP_SCHEMA} {bridges.BRIDGE_ABI_MARKERS['rw_netcdf'].decode()} " \
            "stored_words_record_v1 stored_words_v1 dump_window_v1 dump_sample_window_v1 dump_sample_window_masked_v1"
    reader = directory / bridges.executable_name("rw_netcdf")
    reader.write_text(f"#!/bin/sh\necho '{words}'\n", encoding="utf-8")
    reader.chmod(0o755)
    return reader


def _published(reader: Path) -> None:
    (reader.parent / "BUNDLE.json").write_text(json.dumps({
        "schema": "gpuwm-wheel-bridge-bundle-v1", "platform": bridge_assets.host_platform(), "artifacts": [
            {"artifact": "rw_netcdf", "filename": reader.name, "kind": "executable", "bytes": reader.stat().st_size,
             "sha256": bridge_assets.sha256_file(reader)}]}), encoding="utf-8")


def _said_by_every_door(monkeypatch) -> list[str]:
    """What the check before every command says, and what the reader's own door says."""
    from gpuwm import netcdf_bridge

    monkeypatch.setattr(netcdf_bridge, "_crate_dir", lambda: Path("no-sources"))
    monkeypatch.setattr(bridge_assets, "BUNDLED_ARTIFACTS",
                        [row for row in bridge_assets.BUNDLED_ARTIFACTS if row.name == "rw_netcdf"])
    said = []
    for door in (bridges.check_startup_bridges, netcdf_bridge.resolve_netcdf_bin):
        try:
            door()
        except (OSError, RuntimeError, ValueError) as refused:
            said.append(str(refused))
    return said


@pytest.mark.skipif(os.name == "nt", reason="the reader of the test is a shell script")
@pytest.mark.parametrize("pin", ["9.9.9", "9.10.0"])
@pytest.mark.parametrize("found", ["9.9.8", "pin"])
def test_an_old_reader_is_sent_to_the_version_the_pin_names(site, monkeypatch, pin, found):
    """Two pins, so that a fixed word in the sentence fails; the engine's own version is a third number."""

    import gpuwm

    monkeypatch.setattr(data_assets, "_required_version", _REQUIRED_VERSION)
    monkeypatch.setattr(data_assets, "_pinned_version", lambda name: pin)
    monkeypatch.setattr(gpuwm, "__version__", "8.8.8")
    reader = _old_reader(_install(site, pin if found == "pin" else found))
    native_package.installed.cache_clear()
    said = _said_by_every_door(monkeypatch)
    # A package of another version is not looked at before the start: the reader's own door is the one that stops.
    assert len(said) == (2 if found == "pin" else 1), said
    for text in said:
        assert re.findall(r"gpuwm-native==([0-9.]+[0-9])", text) == [pin], text
        assert "fetch-bridges" not in text.split("gpuwm-native==")[0], text
    assert ("lacks reader capability dump_window_layer_v1" in said[-1]) == (found == "pin"), said
    if found != "pin":
        return
    # The pinned package was published with this very file: the same line would bring it back.
    _published(reader)
    for text in _said_by_every_door(monkeypatch):
        assert "gpuwm-native==" not in text and "pip install -U gpuwm)" in text, text
        assert f"gpuwm-native {pin}, which was published with this file" in text, text


@pytest.mark.skipif(os.name == "nt", reason="the reader of the test is a shell script")
def test_an_old_reader_named_by_its_variable_is_not_sent_to_pip(site, tmp_path, monkeypatch):
    from gpuwm import netcdf_bridge

    _install(site, "9.9.9")
    monkeypatch.setenv(netcdf_bridge.NETCDF_ENV, str(_old_reader(tmp_path)))
    for text in _said_by_every_door(monkeypatch):
        assert f"Unset {netcdf_bridge.NETCDF_ENV}" in text and "pip install" not in text, text


def test_a_data_folder_in_the_wheel_is_not_taken_for_the_sources(site):
    """The wheel ships files under tools/arwen-tui, and no Cargo.toml."""

    from gpuwm import tui_cli

    (site / "tools" / "arwen-tui").mkdir(parents=True)
    said = bridges.artifact_remedy(
        env_var=tui_cli.TUI_ENV,
        filename=bridges.executable_name(tui_cli.TUI_NAME),
        subject="the Rust terminal workspace",
        crate_relative=tui_cli.TUI_CRATE_RELATIVE, artifact=tui_cli.TUI_NAME)
    assert _command(said) == "pip install gpuwm-native==9.9.9"


def test_a_tool_the_package_leaves_out_keeps_its_own_command(site):
    assert native_package.stage_command("rw_hail") == "gpuwm fetch-bridges"
    assert native_package.stage_cause("rw_hail") == ""


def test_the_files_an_older_gpuwm_wheel_left_are_not_looked_at(site):
    """3.0.19 kept them in gpuwm/libexec/bridges.  pip removes them on the upgrade; a copy it could not remove (a
    program that was running on Windows) must not answer for the new version."""

    left = site / "gpuwm" / "libexec" / "bridges"
    left.mkdir(parents=True)
    (left / PROGRAM).write_bytes(b"3.0.19")
    directory = _install(site, "9.9.9")
    candidates = bridges.bridge_candidates("grib2_dump")
    assert directory / PROGRAM in candidates
    assert all(left not in candidate.parents for candidate in candidates)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads the running system's C library")
@pytest.mark.parametrize("libc, has", [("glibc 2.28", True), ("glibc 2.39", True), ("glibc 2.17", False),
                                       ("", False), (None, False)])
def test_pip_is_not_named_where_it_has_no_programs(site, monkeypatch, libc, has):
    """RHEL 7 and musl: pip installs the wheel without programs again and the reader is back at the refusal."""

    monkeypatch.undo()
    monkeypatch.setattr(os, "confstr", lambda name: libc)
    assert native_package._pip_has_programs_for_this_system() is has


def test_a_staged_checkout_reads_its_own_build(tmp_path, monkeypatch):
    root = tmp_path / "checkout"
    staged = native_package.checkout_bridge_dir(root)
    staged.mkdir(parents=True)
    (staged / "BUNDLE.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(native_package, "_ROOT", root)
    monkeypatch.setattr(native_package, "_is_checkout", lambda path: path == root)
    assert bridges.packaged_bridge_dir() == staged


def test_gpuwm_pins_the_package_it_was_released_with_everywhere():
    """With a marker pip would take an older gpuwm, whose wheels hold the programs, where the marker is false."""

    _source_tree()
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    pins = [line for line in project["dependencies"] if re.match(r"gpuwm[-_]native\b", line)]
    version = (ROOT / "gpuwm-native/gpuwm_native/VERSION").read_text(encoding="utf-8").strip()
    assert pins == [f"gpuwm-native=={version}"]
    # Its own version, or the published one it carries (tools/release/bump_version.py holds the record to the tree).
    carried = json.loads((ROOT / "tools/release/carried_companions.json").read_text(encoding="utf-8"))
    assert version == carried.get("gpuwm-native", project["version"])


def test_the_package_declares_its_programs_and_the_repositorys_terms():
    _source_tree()
    document = tomllib.loads((ROOT / "gpuwm-native/pyproject.toml").read_text(encoding="utf-8"))
    assert document["project"]["name"] == native_package.NATIVE_DISTRIBUTION
    assert document["project"]["dependencies"] == []
    assert document["project"]["license-files"] == ["LICENSE", "NOTICE", "licenses/**/*"]
    assert set(document["tool"]["setuptools"]["package-data"][native_package.NATIVE_PACKAGE]) == {
        "VERSION", f"{native_package.NATIVE_SUBDIR}/*"}


def test_gpuwm_itself_declares_no_program():
    _source_tree()
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["setuptools"]["package-data"]
    assert not [pattern for patterns in data.values() for pattern in patterns if "libexec" in pattern]
