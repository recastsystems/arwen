"""HAFS files on the storm-following grid: each lead's grid is centred on the storm.

The mapped engine keeps the largest whole rectangle of one grid a decode, so a
window whose grid moves is decoded one grid a time and merged. Read together,
every such start was refused after its download.
"""
from __future__ import annotations

import hashlib
import json
from datetime import timedelta

import numpy as np
import pytest

import hafs_grib
from gpuwm import mapped_composition, mapped_direct
from gpuwm import mapped_engine_bridge as bridge
from gpuwm.ingest.boundary_stream import (
    POSTED_LEAD_SCHEMA, POSTING_SCHEDULE_NAME, posted_lead_marker_name)
from gpuwm.source_authorities import (
    packaged_authorities, packaged_contributing_mappings, packaged_provenance_files)

STILL = [(20.0, -80.0)] * 3
MOVING = [(20.0, -80.0), (20.5, -80.25), (21.0, -80.75)]
MAPPING, COMPOSITION = (packaged_authorities(hafs_grib.PROFILE)[key] for key in ("mapping", "composition"))


@pytest.fixture
def engine():
    if bridge.find_engine() is None:
        pytest.skip("no mapped engine on this machine")


def _inventory(folder, corners):
    primary, donor = hafs_grib.hafs_window(folder, corners)
    return primary, {"native_surface": primary, "physical_analysis_surface_data": [donor]}


def _authorities():
    return dict(composition=COMPOSITION, mapping=MAPPING,
                provenance=packaged_provenance_files(hafs_grib.PROFILE),
                contributing=packaged_contributing_mappings(hafs_grib.PROFILE), decoders={}, grids=(),
                source_format="grib2")


def test_only_a_grid_that_moved_splits_the_window(tmp_path):
    primary, supplements = _inventory(tmp_path / "still", STILL)
    assert mapped_direct._moving_grid_batches(MAPPING, primary, supplements) is None

    primary, supplements = _inventory(tmp_path / "moving", [MOVING[0], MOVING[0], MOVING[1]])
    batches = mapped_direct._moving_grid_batches(MAPPING, primary, supplements)
    assert [files for _ordinal, files, _roles in batches] == [primary[:2], primary[2:]]
    for _ordinal, files, roles in batches:
        assert roles["native_surface"] == files
        assert roles["physical_analysis_surface_data"] == supplements["physical_analysis_surface_data"]

    # a source whose files share one grid by its mapping is never read here
    gfs = packaged_authorities("gfs-pressure-grib2-v1")["mapping"]
    assert mapped_direct._moving_grid_batches(gfs, [tmp_path / "absent"], {}) is None


def _alignment(time, latitude, terrain):
    return {"schema": "subset", "status": "PASS", "latitude_sha256": latitude, "terrain_subset_sha256": terrain,
            "matched_primary_valid_times": [time], "invariant_across_all_supplement_times": True}


def test_the_receipt_lists_every_grid_of_a_source_that_moves():
    first, second = (_alignment("2026-09-10T00:00:00", "a", "g"), _alignment("2026-09-10T03:00:00", "b", "h"))
    with pytest.raises(mapped_composition.PostedCompositionRefusal, match="latitude_sha256"):
        mapped_composition.merge_batch_alignment([first, second], label="terrain")
    merged = mapped_composition.merge_batch_alignment([first, second], label="terrain", moving_grid=True)
    assert merged["latitude_sha256"] == "a"
    assert merged["invariant_across_all_supplement_times"] is False
    assert merged["grids"] == [
        {"valid_times": ["2026-09-10T00:00:00"], "latitude_sha256": "a", "terrain_subset_sha256": "g"},
        {"valid_times": ["2026-09-10T03:00:00"], "latitude_sha256": "b", "terrain_subset_sha256": "h"}]
    with pytest.raises(mapped_composition.PostedCompositionRefusal, match="status"):
        mapped_composition.merge_batch_alignment([first, {**second, "status": "?"}], label="terrain", moving_grid=True)


def _whole(tmp_path, corners):
    from gpuwm.mapped_authoring import author_input_manifest

    primary, supplements = _inventory(tmp_path / "files", corners)
    owned = _authorities()
    manifest = author_input_manifest(
        tmp_path / "files" / "inputs.json", mapping_path=MAPPING, composition_path=COMPOSITION, primary_files=primary,
        supplement_files=supplements, provenance_files=owned["provenance"],
        contributing_mappings=owned["contributing"], expected_format="grib2")["manifest"]
    batches = mapped_direct._moving_grid_batches(MAPPING, primary, supplements)
    return mapped_direct._decode_companion_by_lead(
        batches, supplements=supplements, input_manifest=manifest["path"], input_manifest_sha256=manifest["sha256"],
        output_root=tmp_path / "out", workers=2, moving_grid=True, **owned)


def _posted(tmp_path, corners):
    primary, supplements = _inventory(tmp_path / "files", corners)
    (tmp_path / "files" / mapped_direct._FETCH_MANIFEST_NAME).write_text(json.dumps({"prep": {
        "primary_files": [path.name for path in primary], "supplement_files": [path.name for path in primary]}}))
    posting = tmp_path / "files" / "posting"
    posting.mkdir()
    named = {"source": "hafs-a", "cycle": "2026-09-10T00"}
    leads = [{"lead": 3 * index, "valid_time": (hafs_grib.CYCLE + index * timedelta(hours=3)).isoformat()}
             for index in range(len(primary))]
    (posting / POSTING_SCHEDULE_NAME).write_text(json.dumps({**named, "shape": "rolling", "leads": leads}))
    for row, path in zip(leads, primary):
        (posting / posted_lead_marker_name(row["lead"])).write_text(json.dumps({
            "schema": POSTED_LEAD_SCHEMA, **named, **row, "objects": [{
                "name": path.name, "bytes": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}]}))
    return mapped_direct._PostedMappedSource(
        posting=posting, input_manifest=tmp_path / "files" / "inputs.json", primary=primary, supplements=supplements,
        workers=2, output_root=tmp_path / "out", **_authorities())


def _held(frames, corners):
    """Every frame stands on its own lead's grid, over that grid's ground."""

    for index, (south, west) in enumerate(corners):
        frame = frames[index]
        assert frame.latitude[0] == pytest.approx(south)
        assert frame.longitude[0] % 360 == pytest.approx(west % 360)
        np.testing.assert_allclose(np.asarray(frame.fields["terrain_height"].values),
                                   hafs_grib.terrain(frame.latitude, frame.longitude))
        assert np.isfinite(np.asarray(frame.fields["soil_temperature"].values)).all()


def test_a_window_whose_grid_moves_is_decoded_grid_by_grid(engine, tmp_path):
    bundle = _whole(tmp_path, MOVING)
    try:
        _held(bundle.frames, MOVING)
        alignment = bundle.alignment_receipt
        assert len(alignment["grids"]) == 3
        assert len(alignment["matched_primary_valid_times"]) == 3
    finally:
        bundle.close()


@pytest.mark.parametrize("corners", [STILL, MOVING], ids=["still", "moving"])
def test_a_hafs_window_is_sealed_as_it_posts(engine, tmp_path, corners):
    # Two decodes: the first interval, then the lead after it.
    source = _posted(tmp_path, corners)
    try:
        source.start()
        _path, _digest, bundle = source.finish()
        _held(bundle.frames, corners)
        assert ("grids" in bundle.alignment_receipt) is (corners is MOVING)
    finally:
        source.close()
