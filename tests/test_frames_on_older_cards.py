"""Units whose compiled code needs more stack on sm_86 and sm_89 than on sm_120: every card is priced at the largest."""
import datetime

import pytest

from gpuwm.config import RunConfig
from gpuwm.core import preflight
from gpuwm.core.kernel_frame_recordings import KERNEL_LOCAL_FRAME_RECORDINGS
from gpuwm.experiment import experiment_from_run_config

OLDER = {"g3": 2336, "kfcup": 1448, "lake": 4528, "sbu_ylin": 2816, "ssib": 2288, "udm": 40864}


def _priced(nz, **selectors):
    run = RunConfig(nx=60, ny=60, nz=nz, dx=3000.0, dy=3000.0, ztop=20000.0, dt=10.0, run_seconds=60.0, moist=True, **selectors)
    return preflight.kernel_local_frame_bytes(experiment_from_run_config(run, start_time=datetime.datetime(2026, 1, 1)))


@pytest.mark.parametrize("unit", sorted(OLDER))
def test_the_price_is_that_of_the_card_that_needs_most(unit):
    read = {}
    for row in KERNEL_LOCAL_FRAME_RECORDINGS:
        if unit in row.frames:
            read[row.compute_capability] = max(read.get(row.compute_capability, 0), row.frames[unit])
    assert read["86"] >= OLDER[unit] and read["89"] >= OLDER[unit] and read["120"] < OLDER[unit]
    assert preflight.KERNEL_MAX_LOCAL_SIZE_BYTES[unit] == OLDER[unit]


def test_udm_to_64_levels_and_kf_cup_are_charged():
    """On an RTX 4090 with its 196,608 stack threads UDM was 369 MiB short and KF-CuP 80 MiB, for its row said 0."""
    assert _priced(50, mp_physics=27)["udm"] == 40864
    assert _priced(100, mp_physics=27)["udm"] == preflight.GENERATED_WORKSPACE_FRAMES["udm"]
    assert _priced(50, mp_physics=8, cu_physics=10, bl_pbl_physics=1, sf_sfclay_physics=1, sf_surface_physics=2)["kfcup"] == 1448


@pytest.mark.parametrize("nz,frame", ((64, 2816), (65, 5376), (128, 5376), (200, 10496), (300, 15616), (1024, 41216)))
def test_sbu_ylin_is_charged_at_every_depth(nz, frame):
    """The compiled frames of sm_89 at the lengths 64, 128, 256, 384 and 1,024."""
    assert _priced(nz, mp_physics=13)["sbu_ylin"] == frame
