"""`gpuwm run --met-em` prices the storage it builds: the shared radiation workspace, not the phase-storage plan."""
import inspect
import re

import numpy as np
import pytest

from gpuwm import prepared_domain_tree_forecast as tree
from gpuwm.core import preflight as pf, resident_main as main
from gpuwm.core.model import SharedRRTMGPChunkWorkspace
from test_child_workspace import DEVICE
from test_resident_main import door, quote, root  # noqa: F401  (door is the settings fixture)


def workspace(exp):
    return SharedRRTMGPChunkWorkspace(nz=exp.root.run.nz, column_chunk=exp.column_chunk,
                                      p_top=exp.vertical.p_top, _array_module=np).nbytes


@pytest.mark.parametrize("size", [dict(dx=3000., dy=3000., dt=15., nx=449, ny=369), dict(nx=154, ny=156), {}])
@pytest.mark.parametrize("mp", [8, 18])
def test_a_lone_main_domain_is_priced_as_this_door_stores_it(mp, size):
    exp = root(mp, **size)
    assert isinstance(quote(exp), main.MainEstimate)      # what stopped the door: no shared workspace in this price
    assert quote(exp).workspace_bytes != workspace(exp)
    own = tree._door_estimate(exp, profile=DEVICE)
    assert not isinstance(own, main.MainEstimate)
    assert own.workspace_bytes == workspace(exp)
    assert own.peak_envelope_bytes >= quote(exp).peak_envelope_bytes


def test_every_price_of_the_door_is_the_door_s_own():
    source = inspect.getsource(tree)
    assert len(re.findall(r"(?<!def )\b_door_estimate\(", source)) == 4
    assert len(re.findall(r"(?<!_door_estimate\()\bestimate_experiment\(\s*exp\b", source)) == 2      # the helper's own two
