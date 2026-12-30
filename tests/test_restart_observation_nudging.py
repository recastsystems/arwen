"""A checkpoint with observation nudging that 3.1.2 or 3.1.3 wrote goes on: the reports have the identity they had there
beside their own, and the arrays of the last call are laid as this version keeps them.
"""
from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm import state_serialization_contract as contract
from gpuwm.fddaobs import earlier

REPORTS = {"rows": 3, "workers": 8, "sha256": "ab" * 32, "original_start_unix_seconds": 1716660000}
#: The digests in the identity of a checkpoint that 3.1.2 wrote.
KERNELS = "7f1a309244067ca6ccd96e6784435eccccc7653b1ea8765c61e9a2c33be5a514"
THETA_M = "8a9e362076fdbf5a23662042710e1efa8e9987272d7a1bed2c4f801051e1c28c"


def _of_3_1_2(moist_theta, kernels=KERNELS):
    """The identity as gpuwm/fddaobs/forecast.py of 3.1.2 made it."""
    identity = {k: v for k, v in REPORTS.items() if k != "workers"}
    identity["cuda_source_sha256"] = kernels
    if moist_theta:
        identity["theta_m_source_sha256"] = THETA_M
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def _setup(identity, earlier_ones=()):
    state = SimpleNamespace(_fddaobs_identity=identity, _fddaobs_earlier_identities=earlier_ones, lateral_boundaries=None)
    for n, name in enumerate(contract.STATE_SETUP_ARRAYS):
        setattr(state, name, np.full((2, 3), n, dtype="f4"))
    for n, name in enumerate(contract.STATE_SETUP_SCALARS):
        setattr(state, name, float(n))
    return state


@pytest.mark.parametrize("moist_theta", [False, True])
def test_the_setup_of_a_checkpoint_of_3_1_2_is_this_one(moist_theta):
    written = _setup(_of_3_1_2(moist_theta))
    here = _setup("another text of the kernels", earlier.identities(REPORTS, moist_theta))
    stored, core = contract.setup_fingerprint(written), contract.setup_core_fingerprint(written)
    assert contract.setup_fingerprint(here) != stored
    assert contract.setup_fingerprint_matches(here, stored)
    assert contract.setup_core_fingerprint_matches(here, core)
    # The copy a checkpoint is hashed from later, and a domain's setup beside its tiles, know them too.
    from tilestream.checkpoint import _SETUP_PASSTHROUGH
    copy = contract.SetupSnapshot(here, contract.setup_snapshot_arrays(here))
    assert contract.setup_fingerprint_matches(copy, stored) and "_fddaobs_earlier_identities" in _SETUP_PASSTHROUGH


def test_other_reports_other_kernels_and_another_start_are_not_this_one():
    here = _setup("another text of the kernels", earlier.identities(REPORTS, False))
    for other in (_of_3_1_2(True), _of_3_1_2(False, "0" * 64), "another"):
        assert not contract.setup_fingerprint_matches(here, contract.setup_fingerprint(_setup(other)))
        assert not contract.setup_core_fingerprint_matches(here, contract.setup_core_fingerprint(_setup(other)))
    moved = _setup(_of_3_1_2(False))
    moved.lateral_boundaries, moved._nest_restart_classification = None, "REBUILT"
    assert not contract.setup_fingerprint_matches(here, contract.setup_fingerprint(moved))
    # Without observation nudging there is nothing to know.
    plain = _setup(None, None)
    assert contract.setup_fingerprint_matches(plain, contract.setup_fingerprint(plain))
    assert not contract.setup_fingerprint_matches(plain, contract.setup_fingerprint(_setup(_of_3_1_2(False))))


def test_the_weights_and_ratios_of_3_1_2_are_laid_as_this_version_keeps_them():
    levels, rows, columns = 4, 3, 5
    rng = np.random.default_rng(2)
    weights = rng.random((6, levels, rows, columns), dtype="f4")
    ratio = rng.random((rows, columns), dtype="f4")
    # kernels.cu: i-ims+(ime-ims+1)*(k-kms+(kme-kms+1)*(j-jms)) cells, six variables each; ime and jme are the edges.
    was = np.full((rows + 1) * (columns + 1) * levels * 6, -1, dtype="f4")
    surface = np.full((rows + 1) * (columns + 1), -1, dtype="f4")
    for v, k, j, i in np.ndindex(weights.shape):
        was[(i + (columns + 1) * (k + levels * j)) * 6 + v] = weights[v, k, j, i]
        surface[i + (columns + 1) * j] = ratio[j, i]
    stored = {"state/fddaobs_savwt": was, "state/p": weights[0], "state/fddaobs_errf": was[:30],
              **{f"state/fddaobs_{name}": surface.copy() for name in ("uratx", "vratx", "tratx")}}
    earlier.laid_as_now(stored, weights.shape[1:])
    assert stored["state/fddaobs_savwt"].tobytes() == weights.tobytes()
    assert stored["state/fddaobs_savwt"].shape == weights.shape
    for name in ("uratx", "vratx", "tratx"):
        assert np.array_equal(stored[f"state/fddaobs_{name}"], ratio)
    assert stored["state/fddaobs_errf"].size == 30
    # What lies so already, and what belongs to another domain, stays for the comparison of shapes.
    again = dict(stored, **{"state/fddaobs_vratx": surface[:-1]})
    kept = dict(again)
    earlier.laid_as_now(again, weights.shape[1:])
    assert all(again[key] is kept[key] for key in kept)
    earlier.laid_as_now({}, weights.shape[1:])
