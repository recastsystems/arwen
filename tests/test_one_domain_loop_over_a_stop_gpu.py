"""A forecast of the one-domain loop, stopped and carried on, shows the maxima of the unbroken one in its next file.

``gpuwm.runtime.integrate_prepared_case`` as an ensemble member calls it: with a file at the last step, due or not, and a
checkpoint there.  THE BREAKAGE: a leg that ended between two files set its maxima (updraft helicity, gusts, hail,
lightning) to zero with that file, so the next file showed them since the stop; and in strict numerics, which this battery
runs, REFD_MAX took in the reflectivity of that file.  The file's own writer is replaced by one
that keeps every carrier of the domain at that moment, which is what a file is written from.
"""
from dataclasses import replace
from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.gpu

DT = 6.0
EVERY = 60.0
START = datetime(2026, 12, 29)
WHOLE = {}                                                       # the unbroken forecast, run once


def _prepared():
    from test_resume_window_fields_gpu import _config, _storm
    from tilestream.ranks_gate import fixture
    cfg = replace(_config(), dt=DT, output_interval_s=EVERY)
    state, _ = fixture(cfg)
    _storm(state)
    return SimpleNamespace(cfg=cfg, grid=None, static_fields={}, initial_result=SimpleNamespace(
        state=state, coord=None, initial_perturbation=None))


def _leg(monkeypatch, folder, seconds, *, carried_from=None):
    """``{seconds: carriers}`` at every file of a leg to ``seconds``, and its last checkpoint."""
    import cupy as cp
    from gpuwm import runtime
    from gpuwm.core import streaming
    from gpuwm.core.refl import consume_refl_10cm
    from gpuwm.core.uh_diag import is_tracker_window_slot
    files = {}

    def write(prepared, _folder, valid, **_):
        state = prepared.initial_result.state
        files[(valid - START).total_seconds()] = {
            key: cp.asnumpy(value).tobytes() for key, value in streaming.streamed_store_inventory()(state).items()
            if not is_tracker_window_slot(key.partition("/")[2])}
        if valid != START:
            consume_refl_10cm(state)

    monkeypatch.setattr(runtime, "write_case_output", write)
    summary = runtime.integrate_prepared_case(
        folder, _prepared(), start_time=START, output_title="stop", run_seconds=seconds, history_interval_s=EVERY,
        restart_interval_s=seconds, restart_path=carried_from, write_final_output=True)
    return files, summary


@pytest.mark.parametrize("stop", [78.0, 66.0, 60.0], ids=["between two files", "a step after a file", "on a file"])
def test_the_next_file_is_that_of_the_unbroken_forecast(monkeypatch, tmp_path, stop):
    from gpuwm.io.restart import read_restart_header
    whole = WHOLE or _leg(monkeypatch, tmp_path / "whole", 132.0)[0]
    WHOLE.update(whole)
    assert sorted(whole) == [0.0, 60.0, 120.0, 132.0]
    first, _ = _leg(monkeypatch, tmp_path / "first", stop)
    checkpoint, = (tmp_path / "first").glob("gpuwmrst_d01_*.npz")
    second, _ = _leg(monkeypatch, tmp_path / "second", 132.0, carried_from=checkpoint)
    assert sorted(second) == [120.0, 132.0]
    for at in sorted(second):
        assert whole[at].keys() == second[at].keys()
        assert [key for key in whole[at] if whole[at][key] != second[at][key]] == [], at
    assert read_restart_header(checkpoint)["maxima_since_seconds"] == 60.0
    maxima = [key for key in whole[120.0] if key.startswith(("scratch/sv_", "scratch/up_heli_max"))]
    assert any(any(whole[120.0][key]) for key in maxima)
