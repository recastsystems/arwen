"""A storm merge on, or from, HAFS files on the storm-following grid.

Each lead's grid is centred on the storm and the mapped engine reads one grid
a decode. A merge read its background, and its donor, whole in one decode, so
either on that grid was refused after its download.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import hafs_grib
from gpuwm import bridges, mapped_direct, storm_merge
from gpuwm import mapped_engine_bridge as bridge
from gpuwm.source_authorities import (
    packaged_authorities, packaged_contributing_mappings, packaged_provenance_files)

START = hafs_grib.CYCLE.isoformat()
#: The donor's grid moves too, and holds the background's core at the start.
BACKGROUND = [(20.0, -80.0), (20.5, -80.25), (21.0, -80.75)]
DONOR = [(19.75, -80.25), (20.25, -80.5)]
CENTRE = (23.0, -76.75)
SHAPE = (26, 28)
MAPPING, COMPOSITION = (packaged_authorities(hafs_grib.PROFILE)[key] for key in ("mapping", "composition"))


@pytest.fixture
def engine():
    if bridge.find_engine() is None:
        pytest.skip("no mapped engine on this machine")


def _window(folder, corners, **options):
    primary, land = hafs_grib.hafs_window(folder, corners, shape=SHAPE, **options)
    return primary, {"native_surface": primary, "physical_analysis_surface_data": [land]}


def _declaration(tmp_path):
    primary, supplements = _window(tmp_path / "donor-files", DONOR, gust=12.0)
    tokens = ["--storm-merge", "hafs-a", "--storm-center", ",".join(map(str, CENTRE)),
              "--storm-merge-radius-km", "60", "--storm-merge-width-km", "150"]
    for path in primary:
        tokens += ["--storm-merge-input", str(path)]
    for role, paths in supplements.items():
        for path in paths:
            tokens += ["--storm-merge-supplement", f"{role}={path}"]
    import argparse
    parser = argparse.ArgumentParser()
    storm_merge.add_arguments(parser)
    return storm_merge.declaration(parser.parse_args(tokens))


def _background(tmp_path):
    from gpuwm.mapped_authoring import author_input_manifest

    primary, supplements = _window(tmp_path / "files", BACKGROUND)
    owned = dict(composition=COMPOSITION, mapping=MAPPING,
                 provenance=packaged_provenance_files(hafs_grib.PROFILE),
                 contributing=packaged_contributing_mappings(hafs_grib.PROFILE))
    manifest = author_input_manifest(
        tmp_path / "files" / "inputs.json", mapping_path=MAPPING, composition_path=COMPOSITION,
        primary_files=primary, supplement_files=supplements, provenance_files=owned["provenance"],
        contributing_mappings=owned["contributing"], expected_format="grib2")["manifest"]
    return mapped_direct._decode_companion_by_lead(
        mapped_direct._moving_grid_batches(MAPPING, primary, supplements), supplements=supplements,
        input_manifest=manifest["path"], input_manifest_sha256=manifest["sha256"], output_root=tmp_path / "out",
        workers=2, moving_grid=True, full_initial_frame=True, decoders={}, grids=(), source_format="grib2", **owned)


def test_a_donor_on_the_storm_following_grid_is_read_up_to_the_start(engine, tmp_path):
    doc = _declaration(tmp_path)
    first, _execution, evidence = storm_merge.compose_donor(doc, tmp_path / "first", 2, valid_time=START)
    later = (hafs_grib.CYCLE + hafs_grib.STEP).isoformat()
    second, _execution, _evidence = storm_merge.compose_donor(doc, tmp_path / "second", 2, valid_time=later)
    for composed, time, (south, _west) in ((first, START, DONOR[0]), (second, later, DONOR[1])):
        (frame,) = json.loads((composed / "frames.json").read_text())["frames"]
        assert frame["valid_time"] == time
        assert frame["latitude"]["values"][0] == pytest.approx(south)
    assert [Path(row["path"]).name for row in
            json.loads(evidence["donor-input-manifest.json"])["primary_files"]] == [Path(doc["input_files"][0]).name]


def _merge_tool(monkeypatch):
    """The native merge where it is built, else a stand-in that writes the donor's wind over the whole start."""

    if bridges.find_artifact("GPUWM_STORM_MERGE_BIN", bridges.executable_name("rw_storm_merge"),
                             crate_relative="tools/storm_merge") is not None:
        return
    def run(background, donor, output, *, valid_time, declaration, workers=None):
        document = json.loads((Path(background) / "frames.json").read_text())
        assert [frame["valid_time"] for frame in document["frames"]] == [valid_time]
        assert json.loads((Path(donor) / "frames.json").read_text())["frames"][0]["valid_time"] == valid_time
        shutil.copytree(background, output)
        (field,) = (row for row in document["frames"][0]["fields"] if row["name"] == "eastward_wind")
        values = np.fromfile(output / "frames.f64", "<f8", field["length"] // 8, offset=field["offset"]) + 12.0
        with (output / "frames.f64").open("r+b") as stream:
            stream.seek(field["offset"])
            stream.write(values.tobytes())
        from gpuwm.mapped_composition import _array_sha256
        field["sha256"] = _array_sha256(values.reshape(field["shape"]))
        (output / "frames.json").write_text(json.dumps(document))
        return {"engine_sha256": "0" * 64}, b"{}"
    monkeypatch.setattr(storm_merge, "run_merge", run)


def test_the_start_of_a_window_whose_grid_moves_takes_the_donor_core(engine, tmp_path, monkeypatch):
    _merge_tool(monkeypatch)
    original = _background(tmp_path)
    before = [np.array(original.frames[index].fields["eastward_wind"].values) for index in range(3)]
    merged, binding, evidence = storm_merge.apply_to_bundle(
        original, _declaration(tmp_path), valid_time=START, scratch=tmp_path, workers=2)
    try:
        assert binding["valid_time"] == START and set(binding["evidence_sha256"]) == set(evidence)
        assert merged.frames.valid_times == tuple(
            hafs_grib.CYCLE + index * timedelta(hours=3) for index in range(3))
        start = merged.frames[0]
        row, column = (int(np.argmin(np.abs(axis - value))) for axis, value in
                       ((start.latitude, CENTRE[0]), ((start.longitude + 180) % 360 - 180, CENTRE[1])))
        wind = np.array(start.fields["eastward_wind"].values)
        np.testing.assert_allclose(wind[:, row, column], before[0][:, row, column] + 12.0, atol=0.02)
        snapshots = list(merged.regular_snapshots())
        for index, (south, _west) in enumerate(BACKGROUND):
            assert min(snapshots[index].latitude) == pytest.approx(south)
            if index:
                np.testing.assert_array_equal(merged.frames[index].fields["eastward_wind"].values, before[index])
    finally:
        merged.close()


def test_a_vortex_start_and_a_merge_replace_only_the_frameset_of_the_start(tmp_path):
    from gpuwm.mapped_composition import PostedFrames

    times = [hafs_grib.CYCLE + index * hafs_grib.STEP for index in range(3)]
    def part(*valid):
        frames = object.__new__(bridge.FrameSet)
        frames._entries = [{"valid_time": value.isoformat()} for value in valid]
        return frames
    whole = part(*times)
    assert storm_merge.start_frames(whole, START) is whole
    parts = [part(*times[:2]), part(times[2])]
    window = PostedFrames(times, None)
    for item in parts:
        window.add_part(item)
    assert storm_merge.start_frames(window, START) is parts[0]
    assert storm_merge.start_frames(window, "2026-09-09T00:00:00") is None
    changed = part(*times[:2])
    stitched = storm_merge.with_start(window, parts[0], changed)
    assert [stitched._part(index) for index in range(3)] == [(changed, 0), (changed, 1), (parts[1], 0)]
    assert stitched.valid_times == tuple(times)
    assert storm_merge.with_start(window, parts[0], part(times[0])) is None
    assert storm_merge.start_frames(SimpleNamespace(), START) is None


def test_the_start_of_a_window_whose_grid_moves_takes_the_relocated_vortex(engine, tmp_path, monkeypatch):
    """The transform itself needs a card; here it hands the start back with its wind doubled."""

    from gpuwm.mapped_composition import _array_sha256
    from gpuwm.tc import mapped_vortex

    def relocate(*, library, input_directory, output_directory, valid_time, **_options):
        output = Path(shutil.copytree(input_directory, output_directory))
        document = json.loads((output / "frames.json").read_text())
        assert [frame["valid_time"] for frame in document["frames"]] == [valid_time]
        (field,) = (row for row in document["frames"][0]["fields"] if row["name"] == "eastward_wind")
        values = 2 * np.fromfile(output / "frames.f64", "<f8", field["length"] // 8, offset=field["offset"])
        with (output / "frames.f64").open("r+b") as stream:
            stream.seek(field["offset"])
            stream.write(values.tobytes())
        field["sha256"] = _array_sha256(values.reshape(field["shape"]))
        (output / "frames.json").write_text(json.dumps(document))
        (output / "tc-transform.json").write_text("{}")
        member = {"centre_deg": list(CENTRE), "minimum_sea_level_pressure_pa": 99000.0, "rmw_m": 50000.0}
        record = {"latitude_deg": CENTRE[0], "longitude_deg": CENTRE[1], "minimum_pressure_pa": 98000.0,
                  "maximum_wind_m_s": 40.0, "radius_maximum_wind_m": 40000.0}
        return output / "frames.json", {}, member, record

    library = tmp_path / "library"
    library.write_bytes(b"")
    vitals = tmp_path / "vitals.json"
    vitals.write_text("{}")
    monkeypatch.setattr(mapped_vortex, "relocate", relocate)
    monkeypatch.setattr(mapped_vortex, "library_path", lambda: library)
    original = _background(tmp_path)
    before = [np.array(original.frames[index].fields["eastward_wind"].values) for index in range(3)]
    moved, _binding, _evidence = mapped_vortex.apply_to_bundle(
        original, {"vitals": str(vitals), "vitals_sha256": hashlib.sha256(b"{}").hexdigest()},
        valid_time=START, scratch=tmp_path)
    try:
        for index, factor in enumerate((2, 1, 1)):
            np.testing.assert_array_equal(
                moved.frames[index].fields["eastward_wind"].values, factor * before[index])
    finally:
        moved.close()


@pytest.mark.parametrize("transform", ["storm_merge", "vortex_init"])
def test_the_preparation_decodes_a_transformed_start_grid_by_grid(tmp_path, monkeypatch, transform):
    from test_mapped_direct import _install_prepare_fakes

    args, *_ = _install_prepare_fakes(monkeypatch, tmp_path, domain_count=1, backend="cpu")
    batches = [(0, ["f000"], {}), (1, ["f003"], {})]
    seen = {}

    class Decoded(Exception):
        pass

    def decode(given, **options):
        seen.update(options, batches=given)
        raise Decoded

    monkeypatch.setattr(mapped_direct, "_moving_grid_batches", lambda *_args: batches)
    monkeypatch.setattr(mapped_direct, "_decode_companion_by_lead", decode)
    with pytest.raises(Decoded):
        mapped_direct.prepare_mapped_wrf(**args, **{transform: {"source": "hafs-a"}})
    assert seen["batches"] is batches
    assert seen["moving_grid"] and seen["full_initial_frame"]
