"""The points of traj_opt = 1 in a checkpoint of a domain in windows: their file goes in and comes back."""
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.core.streaming import StreamedDomain
from tilestream import physics_inventory, restart_stream


class Reached(Exception):
    pass


def test_a_checkpoint_of_windows_holds_the_file_of_the_points(monkeypatch, tmp_path):
    value, prefix = np.zeros((2, 2), np.float32), np.arange(40, dtype=np.uint8)
    monkeypatch.setattr(physics_inventory, "carrier_manifest", lambda state: {"state/thp": value})

    def inspect(setup, template, stored, elapsed):
        np.testing.assert_array_equal(stored["trajectory/output_prefix"], prefix)
        raise Reached

    monkeypatch.setattr(restart_stream, "domain_header_view", inspect)
    with pytest.raises(Reached):
        restart_stream.write_streamed_restart(
            tmp_path / "restart.npz", {"state/thp": value}, object(), setup=object(), template_state=object(),
            scalars={"elapsed_seconds": 0.0}, check_pinned=False, trajectory=({"records": 3}, prefix))


def test_the_points_are_read_from_the_domain_the_windows_follow():
    points = SimpleNamespace(checkpoint_metadata=lambda: ("row", "prefix"))
    run = SimpleNamespace(domain_state=SimpleNamespace(_trajectory=points))
    assert StreamedDomain._points_so_far(SimpleNamespace(_run=run)) == ("row", "prefix")
    for run in (None, SimpleNamespace(domain_state=None), SimpleNamespace(domain_state=SimpleNamespace())):
        assert StreamedDomain._points_so_far(SimpleNamespace(_run=run)) is None


def test_the_file_of_the_checkpoint_is_kept_for_the_points(monkeypatch):
    validated = SimpleNamespace(trajectory={"records": 3}, apply=lambda: "info")
    stream = SimpleNamespace(_run=SimpleNamespace(cfg=None), scalars=None)
    assert StreamedDomain.apply_restart(stream, validated) == "info"
    assert stream.trajectory_checkpoint == {"records": 3}
