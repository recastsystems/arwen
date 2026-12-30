"""The price of the NSSL fallout above 256 levels, and nothing new at or below."""
import pytest

from gpuwm.core import nssl2_contract, preflight


@pytest.mark.parametrize("capacity,frame", [(256, 15504), (320, 19380), (384, 23256), (448, 27132), (512, 31008)])
def test_the_frame_grows_with_the_capacity(capacity, frame):
    assert preflight.nssl_deep_frame_bytes("nssl2_driver_support", capacity) == frame


@pytest.mark.parametrize("nz,capacity", [(49, 256), (128, 256), (256, 256), (257, 320), (300, 320), (321, 384),
                                         (384, 384), (385, 448), (512, 512)])
def test_the_capacity_a_column_compiles(nz, capacity):
    assert nssl2_contract.fallout_capacity(nz) == capacity
    assert nssl2_contract.fallout_defines(nz) == (() if nz <= 256 else (("NSSL2_KMAX_GENERIC", capacity),))
