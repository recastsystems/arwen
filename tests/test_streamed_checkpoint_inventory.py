"""Output scratch cannot prevent a production streamed checkpoint."""
import numpy as np
import pytest

from gpuwm.io import restart
from tilestream import physics_inventory, restart_stream


class ReachedValidatedHeader(Exception):
    pass


@pytest.mark.parametrize("mode", ["complete", "output_scratch", "missing_state", "unknown_scratch"])
def test_streamed_checkpoint_classifies_extra_output_without_dropping_state(monkeypatch, tmp_path, mode):
    value = np.zeros((2, 2), dtype=np.float32)
    arrays = {"state/thp": value}
    if mode == "output_scratch":
        arrays["scratch/refl_10cm"] = value.copy()
    elif mode == "missing_state":
        arrays = {"scratch/refl_10cm": value.copy()}
    elif mode == "unknown_scratch":
        arrays["scratch/unclassified_future_carrier"] = value.copy()
    monkeypatch.setattr(physics_inventory, "carrier_manifest", lambda state: {"state/thp": value})

    # The held reflectivity is checkpointed beside the state: the REFD_MAX
    # windows read it on the first step after a frame
    # (restart.HELD_OUTPUT_SCRATCH_SLOTS).  An unknown slot still refuses.
    members = ({"state/thp", "scratch/refl_10cm"} if mode == "output_scratch"
               else {"state/thp"})

    def inspect_header(setup, template, stored, elapsed):
        assert set(stored) == members
        raise ReachedValidatedHeader

    monkeypatch.setattr(restart_stream, "domain_header_view", inspect_header)
    expected = (restart_stream.RestartRefused if mode == "missing_state"
                else restart.RestartManifestError if mode == "unknown_scratch"
                else ReachedValidatedHeader)
    with pytest.raises(expected):
        restart_stream.write_streamed_restart(
            tmp_path / "restart.npz", arrays, object(), setup=object(),
            template_state=object(), scalars={"elapsed_seconds": 0.0}, check_pinned=False)
    assert not (tmp_path / "restart.npz").exists()


@pytest.mark.parametrize("lifecycle, kept", [("NOT_STARTED", False), ("STARTED", True), (None, True)])
def test_a_nest_that_waits_for_its_start_leaves_its_reflectivity_out(monkeypatch, tmp_path, lifecycle, kept):
    """A whole run has none for it; in tiles the store's zeros were written into the file."""
    value = np.zeros((2, 2), dtype=np.float32)
    store = {"state/thp": value, "scratch/refl_10cm": value.copy()}
    monkeypatch.setattr(physics_inventory, "carrier_manifest", lambda state: {"state/thp": value})

    def inspect_header(setup, template, stored, elapsed):
        assert ("scratch/refl_10cm" in stored) is kept and "state/thp" in stored
        raise ReachedValidatedHeader

    monkeypatch.setattr(restart_stream, "domain_header_view", inspect_header)
    with pytest.raises(ReachedValidatedHeader):
        restart_stream.write_streamed_restart(
            tmp_path / "restart.npz", store, object(), setup=object(), template_state=object(),
            scalars={"elapsed_seconds": 0.0}, check_pinned=False,
            tree_header=None if lifecycle is None else {"domain_lifecycle": lifecycle})
    assert "scratch/refl_10cm" in store          # the run's own store keeps its slot


@pytest.mark.parametrize("started, slots", [(True, ("refl_10cm", "uh_follow_window")), (False, ("uh_follow_window",))])
def test_beside_storm_nests_a_waiting_nest_names_no_reflectivity(started, slots):
    from types import SimpleNamespace as NS
    plane = np.zeros((2, 2), dtype=np.float32)
    state = NS(_scratch={"refl_10cm": plane, "uh_follow_window": plane})
    assert restart._lifecycle_checkpoint_slots(NS(state=state, _started=started)) == slots


def test_streamed_checkpoint_uses_domain_lightning_ratio(monkeypatch, tmp_path):
    from gpuwm.core.gsd_diagnostics import domain_lightning_threat_host

    ltg1 = np.array([[2., 40.], [1., 1.]], dtype=np.float32)
    ltg2 = np.array([[80., 2.], [1., 20.]], dtype=np.float32)
    local_threat = np.column_stack([
        domain_lightning_threat_host(ltg1[:, i], ltg2[:, i]) for i in range(2)
    ])
    arrays = {"scratch/ltg1_max": ltg1, "scratch/ltg2_max": ltg2,
              "scratch/ltg3_max": local_threat.copy()}
    expected = domain_lightning_threat_host(ltg1, ltg2)
    assert not np.array_equal(local_threat, expected)
    monkeypatch.setattr(physics_inventory, "carrier_manifest", lambda state: arrays)

    def inspect_header(setup, template, stored, elapsed):
        np.testing.assert_array_equal(stored["scratch/ltg3_max"], expected)
        raise ReachedValidatedHeader

    monkeypatch.setattr(restart_stream, "domain_header_view", inspect_header)
    with pytest.raises(ReachedValidatedHeader):
        restart_stream.write_streamed_restart(
            tmp_path / "restart.npz", arrays, object(), setup=object(),
            template_state=object(), scalars={"elapsed_seconds": 0.0}, check_pinned=False)
    np.testing.assert_array_equal(arrays["scratch/ltg3_max"], local_threat)
