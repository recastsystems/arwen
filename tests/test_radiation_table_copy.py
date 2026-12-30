"""Two slabs of one domain share the radiation tables on the host."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from gpuwm.core import rrtmgp


@pytest.mark.parametrize("name", ["GasTables", "CloudTables"])
def test_a_table_set_may_gain_a_plan_while_it_is_copied(monkeypatch, name):
    tables = object.__new__(getattr(rrtmgp, name))
    for k in range(4):
        object.__setattr__(tables, f"part{k}", np.full(3, k, np.float32))

    def asarray(value, dtype=None):
        # The slab on another card stores its plan at this moment.
        object.__setattr__(tables, f"_plan{len(vars(tables))}", object())
        return np.asarray(value, dtype)

    card = NS(asarray=asarray, ascontiguousarray=np.ascontiguousarray,
              float32=np.float32, int32=np.int32, bool_=np.bool_)
    monkeypatch.setattr(rrtmgp, "_upload_once", lambda owner, upload: upload(card))
    values = tables.to_device()
    assert [float(values[f"part{k}"][0]) for k in range(4)] == [0, 1, 2, 3]
    assert not any(key.startswith("_plan") for key in values)
