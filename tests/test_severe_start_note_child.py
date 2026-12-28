"""A downscaled child's history says from when the severe weather maxima count, as every other domain's does."""

from datetime import datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest

NOTE = "SEVERE_DIAGNOSTICS_START_MINUTES"
START = datetime(2011, 5, 24, 20)


def _header(monkeypatch, tmp_path, *, severe, minutes=15.0, begins=START, chain_start=None):
    """The global attributes the child's writer is handed for one frame of a domain that begins at ``begins``."""
    import gpuwm.io.wrfout as wrfout
    import gpuwm.offline_child_run as run

    seen = {}

    class Writer:
        def __init__(self, path, **kwargs):
            seen.update(kwargs["global_attrs"])

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def write_frame(self, *args):
            pass

    monkeypatch.setattr(wrfout, "WrfoutWriter", Writer)
    monkeypatch.setattr(run, "_output_fields", lambda *a, **k: {})
    monkeypatch.setattr(run, "soil_layer_count", lambda cfg: 4)
    lat, lon = np.meshgrid(np.linspace(35.0, 36.0, 30), np.linspace(-98.0, -97.0, 40), indexing="ij")
    run._write_frame(
        tmp_path / "wrfout_d02", None,
        SimpleNamespace(grid_id=2, dt=6.0, hybrid_opt=2, etac=0.2, nx=40, ny=30, nz=10, dx=3000.0, dy=3000.0,
                        enable_severe_diagnostics=severe, severe_diagnostics_start_minutes=minutes),
        SimpleNamespace(valid_time=begins, fields={"XLAT": lat, "XLONG": lon}),
        begins, {}, SimpleNamespace(i_parent_start=7, j_parent_start=7, parent_grid_ratio=3),
        simulation_start=chain_start)
    return seen


@pytest.mark.parametrize("minutes", [15.0, 7.5, 0.0])
def test_a_childs_file_says_from_when_the_maxima_count(monkeypatch, tmp_path, minutes):
    header = _header(monkeypatch, tmp_path, severe=True, minutes=minutes)
    assert header[NOTE] == np.float32(minutes)
    assert header["START_DATE"] == "2011-05-24_20:00:00"


def test_a_later_segment_counts_from_the_start_of_the_chain(monkeypatch, tmp_path):
    """START_DATE plus the minutes is when counting began: the same moment in every segment of a following child."""
    first = _header(monkeypatch, tmp_path, severe=True)
    later = _header(monkeypatch, tmp_path, severe=True, begins=START + timedelta(minutes=30), chain_start=START)
    assert later[NOTE] == first[NOTE] == np.float32(15.0)
    assert later["START_DATE"] == first["START_DATE"] == "2011-05-24_20:00:00"


def test_without_the_severe_fields_the_header_gains_nothing(monkeypatch, tmp_path):
    on, off = (_header(monkeypatch, tmp_path, severe=severe) for severe in (True, False))
    assert set(on) - set(off) == {NOTE} and not set(off) - set(on)
