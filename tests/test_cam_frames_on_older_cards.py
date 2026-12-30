"""The CAM5 units need more stack on sm_86 and sm_89 than on sm_120, and every card is priced at the largest."""
import pytest

from gpuwm.core import preflight
from gpuwm.core.kernel_frame_recordings import KERNEL_LOCAL_FRAME_RECORDINGS


@pytest.mark.parametrize("unit,frame", (("cammgmp", 4736), ("camzm", 1560), ("uwshcu", 4328)))
def test_the_cam_units_are_priced_for_the_card_that_needs_most(unit, frame):
    """2,832, 64 and 2,416 bytes were read on an sm_120 card alone. With 1,536 threads on each of the 128 processors of
    an sm_89 card the stack of mp_physics 11 is 696 MiB, and 339 were priced."""
    read = {row.compute_capability: row.frames[unit] for row in KERNEL_LOCAL_FRAME_RECORDINGS if unit in row.frames}
    assert {"86", "89", "120"} <= set(read) and read["86"] == read["89"] == frame > read["120"]
    assert preflight.KERNEL_MAX_LOCAL_SIZE_BYTES[unit] == frame
