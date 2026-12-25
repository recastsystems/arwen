"""Every publication phase uses one exact distribution contract: ten files on PyPI, the source archive on GitHub."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import importlib.util
from pathlib import Path
import re

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
VERSION = "9.8.7"
TAG = "v" + VERSION
COMMIT = "a" * 40
REPOSITORY = "FahrenheitResearch/arwen"


@pytest.fixture(scope="module")
def publication():
    spec = importlib.util.spec_from_file_location("dist_shape_publication", ROOT / "tools/promote_prepared_release.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def row(name):
    return {"filename": name, "bytes": len(name), "sha256": hashlib.sha256(name.encode()).hexdigest()}


@pytest.fixture
def manifest():
    names = [f"gpuwm-{VERSION}-py3-none-any.whl", f"gpuwm-{VERSION}.tar.gz", f"gpuwm_native-{VERSION}-py3-none-any.whl",
             f"gpuwm_native-{VERSION}-py3-none-manylinux_2_28_x86_64.whl",
             f"gpuwm_native-{VERSION}-py3-none-win_amd64.whl",
             f"gpuwm_data-{VERSION}-py3-none-any.whl", f"gpuwm_data-{VERSION}.tar.gz",
             f"gpuwm_kernels-{VERSION}-py3-none-any.whl", f"gpuwm_kernels-{VERSION}.tar.gz",
             f"gpuwm_kernels_startup-{VERSION}-py3-none-any.whl", f"gpuwm_kernels_startup-{VERSION}.tar.gz"]
    carried = [row("gpuwm-carried-physics-v9.8.6-v9.8.7.json"),
               row("gpuwm-carried-physics-v9.8.6-v9.8.7.verification.json")]
    return {"schema": "arwen.publication-assets.v1", "engine_source_revision": COMMIT,
            "desktop_source_revision": "d" * 40,
            "carried_physics": {"schema": "arwen.carried-release-asset.v1", "release_id": "e" * 64,
                                "release": carried[0], "verification": carried[1]},
            "github": {"repository": REPOSITORY, "target_version": TAG, "assets": [
                row(f"gpuwm-bridges-{TAG}-linux-x86_64.zip"), row(f"gpuwm-bridges-{TAG}-win-x86_64.zip"),
                row("bridge-bundle-manifest.json"), *carried]}, "pypi": {"artifacts": [row(name) for name in names]}}


def test_one_manifest_defines_the_engine_wheel_the_native_wheels_and_companion_pairs(publication, manifest):
    plan = publication.load_manifest(manifest, TAG, COMMIT, REPOSITORY)
    assert len(plan["pypi"]["gpuwm"]) == 2
    assert len(plan["pypi"]["gpuwm-native"]) == 3
    assert len(plan["pypi"]["gpuwm-data"]) == 2
    assert len(plan["pypi"]["gpuwm-kernels"]) == 2
    assert len(plan["pypi"]["gpuwm-kernels-startup"]) == 2
    assert {row["filename"] for rows in plan["pypi"].values() for row in rows} == {
        row["filename"] for row in manifest["pypi"]["artifacts"]}


def test_the_source_archive_goes_to_pypi_and_to_github(publication, manifest):
    """3.1.0 left it off PyPI, where people who build from source take it. One row serves both places."""
    archive = f"gpuwm-{VERSION}.tar.gz"
    plan = publication.load_manifest(manifest, TAG, COMMIT, REPOSITORY)
    assert row(archive) in plan["pypi"]["gpuwm"] and archive in plan["expected_names"]


def _with_companion(manifest, package, version):
    for item in manifest["pypi"]["artifacts"]:
        if item["filename"].startswith(package + "-"):
            item.update(row(item["filename"].replace(VERSION, version)))
    if package == "gpuwm_native":
        for item in manifest["github"]["assets"]:
            if item["filename"].startswith("gpuwm-bridges-"):
                item.update(row(item["filename"].replace(TAG, f"v{version}")))
    return manifest


def test_native_programs_and_kernels_of_an_earlier_release_are_carried(publication, manifest):
    """3.1.1 changed the engine's extras alone: its programs and kernel images are 3.1.0's published files."""
    newer = _with_companion(deepcopy(manifest), "gpuwm_native", "9.9.0")
    for package in ("gpuwm_native", "gpuwm_kernels", "gpuwm_kernels_startup"):
        manifest = _with_companion(manifest, package, "9.8.6")
    plan = publication.load_manifest(manifest, TAG, COMMIT, REPOSITORY)
    assert plan["versions"] == {"gpuwm": VERSION, "gpuwm-data": VERSION, "gpuwm-kernels": "9.8.6",
                                "gpuwm-kernels-startup": "9.8.6", "gpuwm-native": "9.8.6"}
    assert plan["native_tag"] == "v9.8.6" and "gpuwm-bridges-v9.8.6-win-x86_64.zip" in plan["expected_names"]
    with pytest.raises(publication.PublicationError, match="gpuwm-native 9.9.0 is newer than the release"):
        publication.load_manifest(newer, TAG, COMMIT, REPOSITORY)


def test_bundles_of_another_release_than_the_native_wheels_are_refused(publication, manifest):
    for item in manifest["pypi"]["artifacts"]:
        if item["filename"].startswith("gpuwm_native-"):
            item.update(row(item["filename"].replace(VERSION, "9.8.6")))
    with pytest.raises(publication.PublicationError, match="missing the native bundles"):
        publication.load_manifest(manifest, TAG, COMMIT, REPOSITORY)


def _with_data(manifest, version):
    for item in manifest["pypi"]["artifacts"]:
        if item["filename"].startswith("gpuwm_data-"):
            item.update(row(item["filename"].replace(VERSION, version)))
    return manifest


def test_the_data_pair_names_its_own_version(publication, manifest):
    """3.0.20 on: a release whose tables did not change carries the data that is already published."""
    plan = publication.load_manifest(manifest, TAG, COMMIT, REPOSITORY)
    assert set(plan["versions"].values()) == {VERSION}
    plan = publication.load_manifest(_with_data(manifest, "9.8.5"), TAG, COMMIT, REPOSITORY)
    assert plan["versions"] == {"gpuwm": VERSION, "gpuwm-data": "9.8.5", "gpuwm-kernels": VERSION,
                                "gpuwm-kernels-startup": VERSION, "gpuwm-native": VERSION}
    assert [item["filename"] for item in plan["pypi"]["gpuwm-data"]] == [
        "gpuwm_data-9.8.5-py3-none-any.whl", "gpuwm_data-9.8.5.tar.gz"]


def test_data_newer_than_the_release_or_of_two_versions_is_refused(publication, manifest):
    mixed = deepcopy(manifest)
    next(item for item in mixed["pypi"]["artifacts"] if item["filename"] == f"gpuwm_data-{VERSION}.tar.gz").update(
        row("gpuwm_data-9.8.5.tar.gz"))
    with pytest.raises(publication.PublicationError, match="one gpuwm-data version"):
        publication.load_manifest(mixed, TAG, COMMIT, REPOSITORY)
    with pytest.raises(publication.PublicationError, match="newer than the release"):
        publication.load_manifest(_with_data(manifest, "9.9.0"), TAG, COMMIT, REPOSITORY)


@pytest.mark.parametrize("missing", range(11))
def test_every_distribution_is_required_at_capture(publication, manifest, missing):
    manifest["pypi"]["artifacts"].pop(missing)
    with pytest.raises(publication.PublicationError, match="exactly"):
        publication.load_manifest(manifest, TAG, COMMIT, REPOSITORY)


@pytest.mark.parametrize("filename", ["gpuwm_native-9.8.7-py3-none-linux_x86_64.whl", "gpuwm_native-9.8.7.tar.gz",
                                      "gpuwm_native-9.8.7-py3-none-manylinux_2_28_aarch64.whl",
                                      "gpuwm-9.8.7-py3-none-manylinux_2_28_x86_64.whl",
                                      "gpuwm-9.8.8-py3-none-any.whl", "gpuwm-data-9.8.7.tar.gz"])
def test_an_extra_or_substituted_platform_is_not_silently_published(publication, manifest, filename):
    manifest["pypi"]["artifacts"].append(row(filename))
    with pytest.raises(publication.PublicationError, match="exactly"):
        publication.load_manifest(manifest, TAG, COMMIT, REPOSITORY)


def test_platform_and_universal_phases_are_disjoint_and_cover_the_native_package(publication, manifest):
    plan = publication.load_manifest(manifest, TAG, COMMIT, REPOSITORY)
    rows = plan["pypi"]["gpuwm-native"]
    native = {row["filename"] for row in publication.phase_rows(rows, "gpuwm-native", "native")}
    pure = {row["filename"] for row in publication.phase_rows(rows, "gpuwm-native", "pure")}
    assert native == {f"gpuwm_native-{VERSION}-py3-none-manylinux_2_28_x86_64.whl",
                      f"gpuwm_native-{VERSION}-py3-none-win_amd64.whl"}
    assert pure == {f"gpuwm_native-{VERSION}-py3-none-any.whl"}
    assert native | pure == {row["filename"] for row in rows}
    assert publication.phase_rows(rows, "gpuwm-native", "all") == rows


@pytest.mark.parametrize("phase", ["native", "pure"])
@pytest.mark.parametrize("project", ["gpuwm", "gpuwm-data", "gpuwm-kernels", "gpuwm-kernels-startup"])
def test_no_other_project_has_an_upload_phase(publication, manifest, phase, project):
    plan = publication.load_manifest(manifest, TAG, COMMIT, REPOSITORY)
    with pytest.raises(publication.PublicationError, match="only gpuwm-native"):
        publication.phase_rows(plan["pypi"][project], project, phase)


def command(steps, operation, project, phase):
    matches = []
    for index, step in enumerate(steps):
        script = step.get("run", "")
        if not re.search(r"promote_prepared_release\.py\s+" + re.escape(operation) + r"\s", script):
            continue
        if not re.search(r"--project\s+" + re.escape(project) + r"(?:\s|$)", script):
            continue
        selected = re.search(r"--phase\s+(\S+)", script)
        if (selected.group(1) if selected else "all") == phase:
            matches.append(index)
    assert len(matches) == 1, (operation, project, phase, matches)
    return matches[0]


def test_index_visibility_gates_every_companion_and_the_native_wheels_before_the_engine():
    workflow = yaml.safe_load((ROOT / ".github/workflows/publish.yml").read_text(encoding="utf-8"))
    jobs = workflow["jobs"]
    # gpuwm-kernels-startup publishes from publish_startup (environment pypi-startup)
    # and gpuwm-native from publish_native (environment pypi-native), in parallel with
    # publish_companions (gpuwm-data + gpuwm-kernels, environment pypi); publish needs all
    # three, so everything the engine wheel pins is indexed before it uploads.
    needs = jobs["publish"]["needs"]
    publish_needs = [needs] if isinstance(needs, str) else needs
    assert "publish_startup" in publish_needs
    assert "publish_companions" in publish_needs
    assert "publish_native" in publish_needs
    for job, phases in (("publish_startup", [("startup", "gpuwm-kernels-startup", "all", "all")]),
                        ("publish_companions", [("data", "gpuwm-data", "all", "all"), ("kernels", "gpuwm-kernels", "all", "all")]),
                        ("publish_native", [("native", "gpuwm-native", "native", "native"), ("pure", "gpuwm-native", "pure", "all")]),
                        ("publish", [("engine", "gpuwm", "all", "all")])):
        steps = jobs[job]["steps"]
        previous_wait = -1
        for identifier, project, stage_phase, wait_phase in phases:
            stage = command(steps, "stage-missing", project, stage_phase)
            assert steps[stage]["id"] == identifier
            uploads = [i for i, step in enumerate(steps)
                       if step.get("uses", "").startswith("pypa/gh-action-pypi-publish@")
                       and step.get("if") == f"steps.{identifier}.outputs.upload_required == 'true'"]
            assert len(uploads) == 1
            wait = command(steps, "wait-index", project, wait_phase)
            assert previous_wait < stage < uploads[0] < wait
            assert "if" not in steps[wait], "a retry with no new uploads must still prove the complete index"
            previous_wait = wait
        assert len([step for step in steps
                    if step.get("uses", "").startswith("pypa/gh-action-pypi-publish@")]) == len(phases)


def test_native_index_gate_allows_missing_universal_files_but_rejects_foreign_bytes(publication, manifest):
    plan = publication.load_manifest(manifest, TAG, COMMIT, REPOSITORY)
    rows = plan["pypi"]["gpuwm-native"]
    native = publication.phase_rows(rows, "gpuwm-native", "native")
    payload = {"info": {"name": "gpuwm-native", "version": VERSION}, "urls": [
        {"filename": row["filename"], "size": row["bytes"], "digests": {"sha256": row["sha256"]}}
        for row in native]}
    result = publication.wait_for_index("gpuwm-native", VERSION, rows, lambda *args: (200, deepcopy(payload)),
                                        clock=lambda: 0, timeout=5, required=native)
    assert result["status"] == "PASS" and result["files"] == 2 and result["attempts"] == 1
    payload["urls"].append({"filename": f"gpuwm_native-{VERSION}-py3-none-any.whl", "size": 1, "digests": {"sha256": "f" * 64}})
    with pytest.raises(publication.PublicationError, match="differs"):
        publication.wait_for_index("gpuwm-native", VERSION, rows, lambda *args: (200, payload), clock=lambda: 0,
                                    timeout=5, required=native)
