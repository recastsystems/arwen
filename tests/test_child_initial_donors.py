from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm import child_inputs
from gpuwm import offline_child as oc
from gpuwm import parent_strip as ps
from test_parent_strip_fingerprint import _parts


def test_donor_snapshot_is_single_use_and_never_crosses_replacement(tmp_path, monkeypatch):
    monkeypatch.setattr(child_inputs, "_settled", lambda st: True)
    f = tmp_path / "initial"
    f.write_bytes(b"a")
    donor = oc.InitialDonors(f)
    donor.state = "old"
    assert donor.take(f) == "old"
    assert donor.take(f) is None
    donor.state = "old"
    g = tmp_path / "new"
    g.write_bytes(b"b")
    g.replace(f)
    assert donor.take(f) is None


@pytest.mark.parametrize("mp", [8, 10, 28])
def test_first_and_later_tables_unchanged(tmp_path, monkeypatch, mp):
    monkeypatch.setattr(child_inputs, "_settled", lambda st: True)
    cfg, placement, contract, _ = _parts(tmp_path / "input", mp=mp)
    strip = ps.select_strip("auto", contract, placement, cfg)
    path = contract.frames[0].path
    geography = SimpleNamespace(terrain=np.zeros((cfg.ny, cfg.nx)), receipt={})
    opts = dict(child_cfg=cfg, target_mp_physics=mp, geography=geography, backend="cpu")
    cached = oc.InitialDonors(path)
    oc.interpolate_parent_initial_state(
        path, placement, physics_binding=contract.physics_binding,
        _initial_donors=cached, **opts)
    assert cached.state is not None

    def tables(held):
        result, _ = ps.strip_boundaries(strip, contract, placement,
                                        initial_donors=held, **opts)
        return result.boundaries.intervals

    expected = tables(None)
    with monkeypatch.context() as m:
        def fail(*args, **kwargs):
            pytest.fail("strip reopened the initial frame")
        m.setattr(oc, "_ParentHistory", fail)
        actual = tables(cached)
    assert actual.donors.identity == expected.donors.identity
    assert actual.first_table == expected.first_table
    for key in (len(actual) - 1, 0):
        assert actual[key].end_frame_sha256 == expected[key].end_frame_sha256


def test_speculative_parent_is_single_use_and_invalidated_on_replace(tmp_path, monkeypatch):
    path = tmp_path / "parent"
    path.write_bytes(b"a")
    monkeypatch.setattr(child_inputs, "_settled", lambda info: True)
    monkeypatch.setattr(oc, "_initial_parent_fields", lambda *args: "validated")
    with child_inputs.input_reads():
        held = oc.InitialDonors(path)
        held.start(path, 8, 1)
        assert held.ready(path) == "validated"
        assert held.ready(path) is None
        held.start(path, 8, 1)
        other = tmp_path / "new"
        other.write_bytes(b"b")
        other.replace(path)
        assert held.ready(path) is None


def test_speculative_failure_leaves_diagnostics_to_the_normal_reader(tmp_path, monkeypatch):
    path = tmp_path / "parent"
    path.touch()
    monkeypatch.setattr(child_inputs, "_settled", lambda info: True)

    def failed(*args):
        raise oc.OfflineChildContractError("bad input")

    monkeypatch.setattr(oc, "_initial_parent_fields", failed)
    with child_inputs.input_reads():
        held = oc.InitialDonors(path)
        held.start(path, 8, 1)
        assert held.ready(path) is None
