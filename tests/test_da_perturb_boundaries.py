"""Per-member lateral boundaries and additive inflation (gpuwm.da.perturb).

Audit S4: spread came from one draw at the start plus RTPS, and members
shared one boundary, so spread died toward the rim.  These tests hold the
two remedies to what their docstrings claim.
"""

import math

import numpy as np
import pytest

from gpuwm.da.perturb import (
    PerturbationConfig,
    additive_inflation,
    boundary_taper,
    gaussian_random_field,
    perturbed_lateral_boundaries,
)
from gpuwm.ingest.lateral_bc import (
    build_lateral_boundaries,
    evaluate_boundary_side,
)

NZ, NY, NX = 8, 40, 48
WIDTH = 5
HOUR = 3600.0


def _cfg(qv_mode="lognormal"):
    fields = [
        {"name": "u", "amplitude": 1.5, "length_scale_km": 6.0},
        {"name": "v", "amplitude": 1.5, "length_scale_km": 6.0},
        {"name": "theta", "amplitude": 0.5, "length_scale_km": 6.0,
         "vertical_scale_levels": 1.0},
        {"name": "qv", "amplitude": 0.05 if qv_mode == "lognormal" else 1e-4,
         "length_scale_km": 6.0, "mode": qv_mode},
    ]
    return PerturbationConfig.from_mapping({
        "dx_km": 1.0, "dy_km": 1.0, "rim_width": WIDTH, "fields": fields})


def _snapshot(offset):
    rng = np.random.default_rng(int(offset * 10))
    return {
        "u": 1.0e5 * (5.0 + offset + rng.normal(0, 0.1, (NZ, NY, NX + 1))),
        "v": 1.0e5 * (2.0 + rng.normal(0, 0.1, (NZ, NY + 1, NX))),
        "theta": 1.0e5 * (10.0 + offset + rng.normal(0, 0.1, (NZ, NY, NX))),
        "phi": 1.0e5 * rng.normal(0, 1.0, (NZ + 1, NY, NX)),
        "mu": rng.normal(0, 10.0, (NY, NX)),
        "qv": 1.0e5 * np.full((NZ, NY, NX), 8.0e-3 + 1e-3 * offset),
    }


def _boundaries(frames=3):
    return build_lateral_boundaries(
        [_snapshot(i) for i in range(frames)],
        [float(i) * HOUR for i in range(frames)], spec_bdy_width=WIDTH)


def _coupling():
    return {"u": np.full((NZ, NY, NX + 1), 1.0e5),
            "v": np.full((NZ, NY + 1, NX), 1.0e5),
            "theta": np.full((NZ, NY, NX), 1.0e5),
            "qv": np.full((NZ, NY, NX), 1.0e5)}


def _member(seed=7, scale=1.0, cfg=None, base=None):
    return perturbed_lateral_boundaries(
        base or _boundaries(), cfg or _cfg(), seed=seed,
        coupling=_coupling(), scale=scale)


def test_scale_zero_is_the_shared_boundary_itself():
    base = _boundaries()
    same, record = perturbed_lateral_boundaries(
        base, _cfg(), seed=1, coupling=_coupling(), scale=0.0)
    assert same is base
    assert "unchanged" in record["note"]


def test_the_start_frame_agrees_with_the_shared_boundary():
    """Frame 0 is the run's start, where the member's own initial state is
    tapered to the shared boundary at the rim; the forcing must agree."""
    base = _boundaries()
    member, _ = _member(base=base)
    for table in ("u", "v", "theta", "qv"):
        for side in ("west", "east", "south", "north"):
            np.testing.assert_array_equal(
                getattr(member.intervals[0].fields[table], side).value,
                getattr(base.intervals[0].fields[table], side).value)


def test_the_perturbation_is_continuous_across_intervals_and_nonzero():
    base = _boundaries()
    member, _ = _member(base=base)
    for table in ("u", "theta", "qv"):
        for side in ("west", "north"):
            end0 = evaluate_boundary_side(
                getattr(member.intervals[0].fields[table], side), HOUR)[0]
            start1 = getattr(member.intervals[1].fields[table], side).value
            np.testing.assert_allclose(end0, start1, rtol=1e-12)
            base_start1 = getattr(base.intervals[1].fields[table],
                                  side).value
            assert np.abs(start1 - base_start1).max() > 0.0


def test_frame_one_is_the_members_own_initial_draw():
    """The forcing ramps into the pattern apply_perturbations drew."""
    cfg = _cfg()
    base = _boundaries()
    member, _ = _member(seed=11, base=base, cfg=cfg)
    draw, _ = gaussian_random_field(
        (NZ, NY, NX + 1), seed=11, name="u", dx_km=1.0, dy_km=1.0,
        length_scale_km=6.0, xp=np, fft_host=True)
    added = (member.intervals[1].fields["u"].west.value
             - base.intervals[1].fields["u"].west.value)
    np.testing.assert_allclose(added, 1.0e5 * 1.5 * draw[..., :WIDTH],
                               rtol=1e-9, atol=1e-6)


def test_members_differ_and_a_member_is_reproducible():
    one, record_one = _member(seed=3)
    again, record_again = _member(seed=3)
    other, record_other = _member(seed=4)
    assert record_one["tables_sha256"] == record_again["tables_sha256"]
    assert record_one["tables_sha256"] != record_other["tables_sha256"]


def test_untouched_tables_and_positive_vapour():
    base = _boundaries()
    member, record = _member(base=base)
    assert set(record["not_perturbed"]) == {"mu", "phi"}
    for interval_m, interval_b in zip(member.intervals, base.intervals):
        assert interval_m.fields["phi"] is interval_b.fields["phi"]
        assert interval_m.fields["mu"] is interval_b.fields["mu"]
        for side in ("west", "east", "south", "north"):
            value = getattr(interval_m.fields["qv"], side)
            for t in (0.0, 0.5 * HOUR, HOUR):
                assert evaluate_boundary_side(value, t)[0].min() > 0.0


def test_a_member_keeps_the_ring_moved_with_the_wind():
    """A member's perturbed interval still serves the moved hydrometeor ring of the shared one."""
    from gpuwm.ingest.lateral_bc import RingMotion, attach_ring_motion, interval_ring_motion
    base = _boundaries()
    motions = [RingMotion(2, {("qr", "west"): np.ones((1, NZ, NY, WIDTH), np.float32)}) for _ in base.intervals]
    for interval, motion in zip(base.intervals, motions):
        attach_ring_motion(interval, motion)
    member, _ = _member(base=base)
    assert [interval_ring_motion(interval) for interval in member.intervals] == motions


def test_the_time_correlation_keeps_later_frames_unit_variance():
    member, record = _member(base=_boundaries(frames=5))
    u = next(entry for entry in record["fields"] if entry["name"] == "u")
    rms = u["uncoupled_rms_per_frame"]
    assert len(rms) == 4
    for value in rms:
        assert 0.5 * 1.5 < value < 1.6 * 1.5


# ---------------------------------------------------------------- additive

def _priors(members=6):
    rng = np.random.default_rng(5)
    return {m: {"u": rng.normal(0, 1, (NZ, NY, NX + 1)).astype(np.float32),
                "v": rng.normal(0, 1, (NZ, NY + 1, NX)).astype(np.float32),
                "thp": rng.normal(0, 1, (NZ, NY, NX)).astype(np.float32),
                "qv": np.full((NZ, NY, NX), 8e-3, np.float32)}
            for m in range(members)}


def test_additive_inflation_keeps_the_mean_and_spares_the_rim():
    noise, record = additive_inflation(_priors(), _cfg(), seed=9, leg=2,
                                       scale=0.25)
    assert set(noise) == set(range(6))
    taper = boundary_taper(NY, NX, WIDTH, xp=np)
    for attribute in ("u", "v", "thp", "qv"):
        stack = np.stack([noise[m][attribute] for m in noise]).astype(
            np.float64)
        scale = np.abs(stack).max()
        assert scale > 0.0
        assert np.abs(stack.mean(axis=0)).max() < 1e-6 * scale
        assert stack.dtype == np.float64
        assert noise[0][attribute].dtype == np.float32
    thp = np.stack([noise[m]["thp"] for m in noise])
    assert np.all(thp[:, :, taper == 0.0] == 0.0)
    fields = {entry["name"]: entry for entry in record["fields"]}
    assert fields["u"]["amplitude"] == pytest.approx(0.25 * 1.5)
    assert 0.3 * 0.375 < fields["u"]["added_rms"] < 1.5 * 0.375
    assert record["mean_removed"] is True


def test_additive_inflation_is_reproducible_and_leg_dependent():
    first, _ = additive_inflation(_priors(), _cfg(), seed=9, leg=2,
                                  scale=0.25)
    again, _ = additive_inflation(_priors(), _cfg(), seed=9, leg=2,
                                  scale=0.25)
    later, _ = additive_inflation(_priors(), _cfg(), seed=9, leg=3,
                                  scale=0.25)
    assert np.array_equal(first[1]["u"], again[1]["u"])
    assert not np.array_equal(first[1]["u"], later[1]["u"])


def test_additive_inflation_off_and_single_member_add_nothing():
    assert additive_inflation(_priors(), _cfg(), seed=1, leg=0,
                              scale=0.0)[0] == {}
    assert additive_inflation(_priors(1), _cfg(), seed=1, leg=0,
                              scale=0.25)[0] == {}
    with pytest.raises(ValueError):
        additive_inflation(_priors(), _cfg(), seed=1, leg=0, scale=-0.1)


def test_a_state_without_tables_is_named_not_refused():
    """The cycle driver records why and runs the shared tables."""
    from types import SimpleNamespace

    from gpuwm.da.perturb import boundary_perturbation_unavailable

    assert boundary_perturbation_unavailable(_boundaries()) is None
    assert "no lateral boundary" in boundary_perturbation_unavailable(None)
    assert "holds no interval" in boundary_perturbation_unavailable(
        SimpleNamespace())
    # Boundary files still on their way: each interval is perturbed as it
    # is loaded (the tests at the end of this file).
    arriving = SimpleNamespace(intervals=SimpleNamespace(bounds=((0, 1),)))
    assert boundary_perturbation_unavailable(arriving) is None


def test_echo_weight_marks_observed_echo_and_fades_around_it():
    """Audit S5: the echo-located noise sits where the radar sees echo."""
    from gpuwm.da.perturb import echo_weight

    z = np.full((NZ, NY, NX), -10.0)
    mask = np.ones((NZ, NY, NX), bool)
    z[2, 18:22, 20:24] = 40.0
    w = echo_weight(z, mask, dx_km=1.0, dy_km=1.0, length_scale_km=3.0)
    assert w.shape == (NY, NX)
    assert np.all(w[18:22, 20:24] == 1.0)
    assert w[0, 0] == 0.0 and 0.0 < w[16, 21] < 1.0
    # Unobserved echo (mask off) does not count.
    w_off = echo_weight(z, np.zeros_like(mask), dx_km=1.0, dy_km=1.0,
                        length_scale_km=3.0)
    assert not w_off.any()


def test_echo_noise_stays_near_echo_and_keeps_the_mean():
    from gpuwm.da.perturb import echo_weight

    rng = np.random.default_rng(3)
    priors = {m: {"u": rng.normal(5, 1, (NZ, NY, NX + 1)),
                  "v": rng.normal(2, 1, (NZ, NY + 1, NX)),
                  "thp": rng.normal(0, 1, (NZ, NY, NX)),
                  "qv": np.full((NZ, NY, NX), 8e-3),
                  "p": np.full((NZ, NY, NX), 9e4)} for m in range(4)}
    z = np.full((NZ, NY, NX), -10.0)
    z[2, 18:22, 20:24] = 40.0
    w = echo_weight(z, np.ones_like(z, bool), dx_km=1.0, dy_km=1.0,
                    length_scale_km=3.0)
    noise, record = additive_inflation(priors, _cfg(), seed=5, leg=2,
                                       scale=1.0, weight=w,
                                       stream="echo-noise")
    plain, _ = additive_inflation(priors, _cfg(), seed=5, leg=2, scale=1.0)
    for field in ("u", "v", "thp", "qv"):
        stack = np.stack([noise[m][field] for m in range(4)])
        np.testing.assert_allclose(stack.mean(axis=0), 0.0, atol=1e-12)
        assert np.abs(stack).max() > 0.0
    thp = np.stack([noise[m]["thp"] for m in range(4)])
    assert np.all(thp[:, :, 0, 0] == 0.0)          # far from the echo
    # Its own stream: not the domain-wide draw scaled.
    assert not np.allclose(noise[0]["thp"][:, 20, 22],
                           plain[0]["thp"][:, 20, 22])


def test_threaded_frame_draws_are_the_serial_tables_byte_for_byte(monkeypatch):
    """THE BREAKAGE: drawn one after another, a 9 km CONUS member's boundary
    frames cost 40 s of one host core at the start of every run while its
    card sat idle.  They are drawn on threads now; the tables must be the
    serial ones exactly, or every member's setup fingerprint moves."""
    import gpuwm.da.perturb as perturb

    base = _boundaries(frames=6)
    threaded, record = _member(base=base)
    monkeypatch.setattr(perturb, "_boundary_draws",
                        lambda draw, indices: {i: draw(i) for i in indices})
    serial, serial_record = _member(base=base)
    assert record["tables_sha256"] == serial_record["tables_sha256"]
    for a, b in zip(threaded.intervals, serial.intervals):
        for table in a.fields:
            for side in ("west", "east", "south", "north"):
                sa, sb = getattr(a.fields[table], side), getattr(b.fields[table], side)
                assert np.asarray(sa.value).tobytes() == np.asarray(sb.value).tobytes()
                assert np.asarray(sa.tendency).tobytes() == np.asarray(sb.tendency).tobytes()


# ------------------------------------------- boundary files still arriving
#
# THE BREAKAGE: a member started while its boundary files were still being
# prepared ran the shared boundary tables, so it lost its spread at the rim,
# and a line in a record was all that said so.  Each interval now takes the
# member's perturbation as it is loaded, and the tables are the ones of a
# member started when every file was there.

class _Tree:
    """A prepared tree of ``frames`` boundary times, written one interval at
    a time by the preparation's own writer."""

    def __init__(self, folder, frames=5, law=False):
        from dataclasses import replace

        from gpuwm.ingest.boundary_stream import PreparedTreeWriter, read_head
        from gpuwm.ingest.lateral_bc import RationalTimeLaw, StateBoundaryFrames
        from gpuwm.ingest.prepared_cache import boundary_schedule
        from test_boundary_stream import PROOF_HEAD, _initial, _met

        def lawful(interval):
            sides = ("west", "east", "south", "north")
            return replace(interval, fields={
                name: type(field)(*(replace(
                    getattr(field, side), time_law=RationalTimeLaw(
                        np.full(getattr(field, side).value.shape, 1e-4),
                        np.full(getattr(field, side).value.shape, 1e-5)))
                    for side in sides))
                for name, field in interval.fields.items()})

        snapshots = [_snapshot(i) for i in range(frames)]
        self.eager = build_lateral_boundaries(
            snapshots, [float(i) * HOUR for i in range(frames)],
            spec_bdy_width=WIDTH)
        if law:
            self.eager = replace(self.eager, intervals=tuple(
                lawful(interval) for interval in self.eager.intervals))
        staging = folder / ".tmp-tree"
        staging.mkdir(parents=True)
        self.root = folder / "tree"
        self.proof = PROOF_HEAD
        self.writer = PreparedTreeWriter(
            staging=staging, output_root=self.root,
            identity={"source": "member-boundaries"}, chained=True)
        held = StateBoundaryFrames(spec_bdy_width=WIDTH, spec_zone=1,
                                   relax_zone=4)
        held.add_snapshot(snapshots[0], index=0)
        self.writer.write_head(
            initial_result=_initial(), met=_met(),
            lbc=boundary_schedule(self.eager), proof_head=PROOF_HEAD,
            forcing=held)
        self.head = read_head(self.root)
        self.written = 0

    def arrive(self, count=1):
        for _ in range(count):
            self.writer.write_segment(
                self.written, self.eager.intervals[self.written])
            self.written += 1

    def seal(self):
        self.arrive(len(self.eager.intervals) - self.written)
        receipt = self.writer.seal_cache()
        self.writer.publish({
            **self.proof,
            "prepared_cache": {"content_sha256": receipt["content_sha256"]},
            "boundary_stream": self.writer.boundary_stream_proof()})

    def shared(self):
        from gpuwm.ingest.boundary_stream import streamed_boundaries
        boundaries = streamed_boundaries(self.root, head=self.head)
        boundaries.intervals.poll_seconds = 0.01
        return boundaries


def _same_tables(got, want, label=""):
    from test_boundary_stream import _assert_same_interval
    _assert_same_interval(got, want, label)


@pytest.mark.parametrize("law", [False, True])
def test_a_member_started_early_has_the_tables_of_one_started_late(
        tmp_path, law):
    tree = _Tree(tmp_path, law=law)
    late, late_record = _member(base=tree.eager)
    tree.arrive()
    # One interval of four is here; making the member must not wait.
    early, record = _member(base=tree.shared())
    assert len(early.intervals) == 4
    assert early.intervals.bounds == tuple(
        (iv.start_seconds, iv.end_seconds) for iv in tree.eager.intervals)
    _same_tables(early.intervals[0], late.intervals[0], 0)
    amplitude = {row["name"]: row["uncoupled_rms_per_frame"]
                 for row in record["fields"]}
    assert amplitude["u"][0] is not None and amplitude["u"][1:] == [None] * 3
    assert record["tables_sha256"] is None and "loaded" in record["applied"]
    for index in range(1, 4):
        tree.arrive()
        got = early.intervals[index]
        _same_tables(got, late.intervals[index], index)
        assert early.intervals[index] is got
        assert np.any(got.fields["u"].west.value
                      != tree.eager.intervals[index].fields["u"].west.value)
    assert early.intervals.tables_sha256() == late_record["tables_sha256"]
    assert [row["uncoupled_rms_per_frame"] for row in record["fields"]] == [
        row["uncoupled_rms_per_frame"] for row in late_record["fields"]]


def test_attaching_an_early_member_waits_for_nothing(tmp_path, monkeypatch):
    """The ensemble driver attaches a member with the call it uses for a
    complete series; one interval is here, and the others may be hours away."""
    from types import SimpleNamespace

    from gpuwm.ingest import lateral_bc

    tree = _Tree(tmp_path)
    tree.arrive()
    base = tree.shared()

    def waits(report):
        raise AssertionError(f"it waits: {report}")

    base.intervals.on_wait = waits
    early, _ = _member(base=base)
    taken = []
    monkeypatch.setattr(lateral_bc, "attach_streaming_lateral_boundaries",
                        lambda state, boundaries: taken.append(boundaries))
    for boundaries in (base, early):
        lateral_bc.attach_lateral_boundaries(SimpleNamespace(), boundaries)
    assert taken == [base, early]


def test_a_member_waits_for_its_interval_and_then_perturbs_it(tmp_path):
    import threading

    tree = _Tree(tmp_path, frames=4)
    late, _ = _member(base=tree.eager)
    tree.arrive()
    early, _ = _member(base=tree.shared())
    first = early.intervals[0]
    got = {}
    waiting = threading.Thread(
        target=lambda: got.setdefault("interval", early.intervals[2]))
    waiting.start()
    waiting.join(0.3)
    assert waiting.is_alive()
    # The interval already made stays readable while that one is waited for.
    assert early.intervals[0] is first
    tree.arrive(2)
    waiting.join(30.0)
    _same_tables(got["interval"], late.intervals[2])


def test_a_member_carried_on_late_draws_the_same_frames(tmp_path):
    """A run that goes on at hour 5 asks for interval 5 first."""
    tree = _Tree(tmp_path, frames=9)
    late, record = _member(base=tree.eager)
    tree.seal()
    resumed, _ = _member(base=tree.shared())
    for index in (5, 6, 2, 7, 0):
        _same_tables(resumed.intervals[index], late.intervals[index], index)
    assert resumed.intervals.tables_sha256() == record["tables_sha256"]
    walked, _ = _member(base=tree.shared())
    for index, interval in enumerate(walked.intervals):
        _same_tables(interval, late.intervals[index], index)


def test_the_checkpoint_names_the_same_forcing_early_and_late(tmp_path):
    """A set written before the files were complete is carried on after."""
    from test_boundary_stream import _state

    from gpuwm.io import restart
    from gpuwm.state_serialization_contract import (
        lateral_boundary_prefix_identity, setup_fingerprint)

    tree = _Tree(tmp_path)
    late, _ = _member(base=tree.eager)
    other, _ = _member(seed=8, base=tree.eager)
    tree.arrive(2)
    early, _ = _member(base=tree.shared())
    state = _state(early)
    stream = restart._pre_seal_intervals(state)
    assert stream is early.intervals
    assert stream.head_sha256 == tree.head["head_sha256"]
    assert restart._hashes_setup_later(state)
    before = lateral_boundary_prefix_identity(
        restart._ReadyPrefixState(state, stream))
    whole = lateral_boundary_prefix_identity(_state(late))
    assert len(before["intervals"]) == 2
    assert before["intervals"] == whole["intervals"][:2]
    # The check every checkpoint before the seal passes: each interval ends
    # where the next begins.
    for document in (before, whole):
        restart._validated_forcing_prefix(
            document, label="live", path=tmp_path / "set")
    assert before["intervals"] != lateral_boundary_prefix_identity(
        _state(other))["intervals"][:2]
    tree.seal()
    assert restart._pre_seal_intervals(state) is None
    assert setup_fingerprint(state) == setup_fingerprint(_state(late))
    assert setup_fingerprint(state) != setup_fingerprint(_state(tree.eager))


def test_an_edge_numbered_as_it_is_read_is_named_by_the_sealed_interval(tmp_path):
    """A mass that gets its number as its interval is read: the end of a frame
    is known from the sealed interval, so the start must be too."""
    from dataclasses import replace
    from test_boundary_stream import _state

    from gpuwm.io import restart
    from gpuwm.state_serialization_contract import (
        lateral_boundary_prefix_identity)

    def numbered(interval):
        made = replace(interval, fields={
            **interval.fields, "nr": interval.fields["qv"]})
        object.__setattr__(made, "sealed_interval", interval)
        return made

    tree = _Tree(tmp_path)
    late, _ = _member(base=replace(tree.eager, intervals=tuple(
        numbered(interval) for interval in tree.eager.intervals)))
    tree.arrive(2)
    base = tree.shared()
    base.intervals.give_numbers(numbered)
    early, _ = _member(base=base)
    _same_tables(early.intervals[1], late.intervals[1])
    state = _state(early)
    before = lateral_boundary_prefix_identity(
        restart._ReadyPrefixState(state, restart._pre_seal_intervals(state)))
    whole = lateral_boundary_prefix_identity(_state(late))
    assert "nr" in before["intervals"][0]["fields"]
    assert before["intervals"] == whole["intervals"][:2]
    for document in (before, whole):
        restart._validated_forcing_prefix(
            document, label="live", path=tmp_path / "set")


def test_the_clock_check_still_reads_the_shared_winds(tmp_path):
    from gpuwm.ingest.boundary_stream import keep_interval_check

    tree = _Tree(tmp_path)
    tree.seal()
    base = tree.shared()
    early, _ = _member(base=base)
    seen = []
    early.intervals[0]
    keep_interval_check(early.intervals, seen.append)
    early.intervals[1], early.intervals[2], early.intervals[1]
    assert seen == [base.intervals[1], base.intervals[2]]


def test_an_interval_is_made_beside_the_model(tmp_path):
    tree = _Tree(tmp_path)
    late, _ = _member(base=tree.eager)
    tree.arrive(2)
    early, _ = _member(base=tree.shared())
    assert not early.intervals.prefetch(2)          # not prepared yet
    assert early.intervals.prefetch(1)
    early.intervals._loading.join(30.0)
    assert 1 in early.intervals._members
    assert not early.intervals.prefetch(1)          # already here
    _same_tables(early.intervals[1], late.intervals[1])


class _Records:
    """A series that keeps two intervals and names itself by its records, as
    the tables made from a parent strip do."""

    window_cache_size = 2
    validate = None

    def __init__(self, intervals):
        self.intervals = tuple(intervals)
        self.bounds = tuple((iv.start_seconds, iv.end_seconds)
                            for iv in intervals)

    def __len__(self):
        return len(self.bounds)

    def __getitem__(self, index):
        return self.intervals[index]

    def setup_digest(self, digest):
        digest.update(b"the records")
        return "records:" + digest.hexdigest()

    def prefix(self, count):
        return _Records(self.intervals[:count])


def test_members_on_a_long_lazy_series_stay_small_and_are_told_apart():
    from dataclasses import replace

    from test_boundary_stream import _state

    from gpuwm.state_serialization_contract import setup_fingerprint

    eager = _boundaries(frames=6)
    base = replace(eager, intervals=_Records(eager.intervals))
    late, _ = _member(base=eager)
    one, _ = _member(base=base)
    for index, interval in enumerate(one.intervals):
        _same_tables(interval, late.intervals[index], index)
        assert len(one.intervals._members) <= 2
    names = [setup_fingerprint(_state(each)) for each in (
        base, one, _member(base=base)[0], _member(seed=8, base=base)[0])]
    assert names[1] == names[2]
    assert len(set(names)) == 3
    first = one.intervals.prefix(3)
    assert len(first) == 3
    _same_tables(first[2], late.intervals[2])
