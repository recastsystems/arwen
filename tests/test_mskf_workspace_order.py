"""The Kain-Fritsch launch asks for its workspaces from the largest down (gpuwm.core.mskf._workspaces)."""
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.core import mskf


@pytest.mark.parametrize("aerosol", [True, False])
@pytest.mark.parametrize("nz, columns", [(50, 5544), (50, 3328), (80, 64)])
def test_the_largest_workspace_is_asked_for_first(nz, columns, aerosol):
    asked = []

    def empty(n, dtype):
        asked.append(int(n) * np.dtype(dtype).itemsize)
        return np.broadcast_to(np.zeros((), dtype), (int(n),))

    xp = SimpleNamespace(empty=empty, float32=np.float32, float64=np.float64)
    floats, doubles, species = mskf._workspaces(xp, nz, columns, aerosol=aerosol)
    assert asked == sorted(asked, reverse=True) and len(asked) == 3
    assert (floats.dtype, doubles.dtype, species.dtype) == (np.float32, np.float64, np.float64)
    assert floats.size == mskf.workspace_floats(nz, columns)
    assert doubles.size == mskf.workspace_doubles(nz, columns)
    assert species.size == (mskf.workspace_aerosol_doubles(nz, columns) if aerosol else 1)
    assert sum(asked) == mskf.workspace_bytes(nz, columns, aerosol=aerosol) + (0 if aerosol else 8)
