"""Exercise the actual preparation and forecast handoff with a live reader."""
from threading import Event
from types import SimpleNamespace

import pytest

from gpuwm.ingest.boundary_stream import (
    PreparedTreeWriter, StreamedIntervals, bind_head, concurrent_forcing_build,
    run_chained, segment_marker_path, verify_seal,
)
from gpuwm.ingest.lateral_bc import StateBoundaryFrames
from gpuwm.ingest.prepared_cache import PreparedHeadReader, boundary_schedule

from test_boundary_stream import (
    _assert_same_interval, _initial, _met, _one_shot, _snapshots, _times,
)


@pytest.mark.parametrize("workers", [1, 8])
def test_forecast_can_consume_each_hour_before_the_next_build_finishes(tmp_path, workers):
    count = 10
    snapshots, times = _snapshots(count), _times(count)
    _, reference, boundaries, _ = _one_shot(tmp_path, snapshots)
    identity = {"source": "boundary-stream-test"}
    staging, root = tmp_path / ".preparing", tmp_path / "prepared"
    staging.mkdir()
    head_read = Event()
    third_started = Event()
    consumed = [Event() for _ in boundaries.intervals]

    class Frames(StateBoundaryFrames):
        def add_state(self, state, *, index):
            self.add_snapshot(state, index=index)

    def build(index):
        # A held future time must never delay the previous marker. Require
        # real overlap after the first interval even on single-core CI.
        if index == 1:
            assert not concurrent_forcing_build()
            assert head_read.wait(timeout=10)
        else:
            assert segment_marker_path(root, 0).is_file()
            assert concurrent_forcing_build() == (workers > 1)
            if index == 3:
                third_started.set()
            if index == 2 and workers > 1:
                assert third_started.wait(timeout=10)
            assert consumed[index - 2].wait(timeout=10)
        return None, SimpleNamespace(state=snapshots[index])

    def prepare():
        frames = Frames()
        frames.add_state(snapshots[0], index=0)
        writer = PreparedTreeWriter(staging=staging, output_root=root,
                                    identity=identity, chained=True)
        proof = {"schema": "test-proof", "forcing_hours": list(range(count))}
        try:
            writer.write_head(
                initial_result=_initial(), met=_met(), forcing=frames,
                proof_head=proof, input_manifest_sha256="0" * 64,
                lbc=boundary_schedule(boundaries, fields=frames.inventory))
            writer.stream_forcing_times(count=count, forcing=frames, times=times,
                                        build_forcing_time=build, workers=workers)
            assert consumed[-1].wait(timeout=10)
            digest = writer.seal_cache()["content_sha256"]
            writer.publish({**proof, "prepared_cache": {"content_sha256": digest},
                            "boundary_stream": writer.boundary_stream_proof()})
            return digest
        except BaseException as error:
            writer.fail(error)
            raise

    def forecast(digest):
        try:
            head = bind_head(root, digest)
            reader = PreparedHeadReader(root, head, expected_identity=identity)
            assert reader.verify_all()["status"] == "HEAD_PASS"
            stream = StreamedIntervals(root, head=head, poll_seconds=0.01)
            assert stream.ready_prefix() == 0
            head_read.set()
            for index, expected in enumerate(boundaries.intervals):
                _assert_same_interval(stream[index], expected, index)
                assert stream.ready_prefix() == index + 1
                assert not stream.sealed()
                consumed[index].set()
            return head, stream.consumed_markers()
        finally:
            head_read.set()
            for event in consumed:
                event.set()

    digest, (head, consumed_markers) = run_chained(
        prepared_root=root, prepare=prepare, forecast=forecast, poll_seconds=0.01)
    sealed = verify_seal(root, head=head, consumed=consumed_markers)
    assert sealed["content_sha256"] == digest == reference["content_sha256"]
