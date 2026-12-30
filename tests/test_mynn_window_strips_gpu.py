"""The boundary layer of a domain in tiles solves a row of columns once and hands it to the next window.

THE BREAKAGE THIS PREVENTS: a field the scheme writes and the hand-over leaves out keeps the words of the step before,
in rows that are the next window's own. Here every column that was not solved is NaN until it has arrived, and every
field of every window is compared with the domain solved whole, halo rows included.
"""
from __future__ import annotations

import numpy as np
import pytest

from conftest import requires_gpu
from fast_form_columns import NX, NY
from test_mynn_fast_columns_gpu import FORMS, _switch, start

pytestmark = [requires_gpu, pytest.mark.gpu]

CASES = {**FORMS, "wrf_471": {"bl_mynn_version": "wrf_471", "bl_mynn_mixlength": 2}}


class Buffer:
    """What the step asks of a window's state."""

    def __init__(self):
        self._scratch = {}

    def scratch(self, shape, slot, dtype=np.float32):
        import cupy as cp
        if slot not in self._scratch:
            self._scratch[slot] = cp.zeros(shape, dtype)
        return self._scratch[slot]


def _step(atmosphere, fields, lift, options, state):
    from gpuwm.core.mynn_pbl_runtime import mynn_pbl_step
    import cupy as cp
    out = mynn_pbl_step(atmosphere, fields, w=lift, dx=3000.0, delt=18.0, itimestep=5, mp_physics=28, closure=2.6,
                        bl_mynn_cloudpdf=2, state=state, **options)
    return {**{name: cp.asnumpy(a) for name, a in fields.items()},
            **{f"rate {name}": cp.asnumpy(a) for name, a in out.items() if isinstance(a, cp.ndarray)}}


@pytest.mark.parametrize("cut", ["rows", "both"])
@pytest.mark.parametrize("form", CASES)
def test_each_window_holds_the_words_of_the_whole_domain(monkeypatch, form, cut):
    from gpuwm import numerics
    from tilestream import window_bands
    from tilestream.spec import plan_tiles
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setattr(numerics, "_mode", "fast")
    monkeypatch.setattr(window_bands, "PROOF", True)
    _switch(monkeypatch, True, form == "gsd_41")
    options = CASES[form]
    atmosphere, fields, lift = start(options, 3000.0)

    def part(values, rows, cols):
        return {name: a[..., rows, cols].copy() for name, a in values.items()}

    everywhere = slice(0, NY), slice(0, NX)
    whole = _step(part(atmosphere, *everywhere), part(fields, *everywhere), lift.copy(), options, Buffer())
    specs = plan_tiles(NX, NY, NX if cut == "rows" else NX // 2, NY // 3, 3, False,
                       balance_edges=True, align_writeback=True)
    bands = window_bands.WindowBands(specs, {"mynn": (None,)})
    bands.begin()
    solved = 0
    for k, spec in enumerate(specs):
        rows, cols = slice(spec.cj0, spec.cj0 + spec.cny), slice(spec.ci0, spec.ci0 + spec.cnx)
        state = Buffer()
        with bands.window(k, state):
            got = _step(part(atmosphere, rows, cols), part(fields, rows, cols), lift[:, rows, cols].copy(), options,
                        state)
            solved += bands.groups["mynn"]._now[1].height * spec.cnx
        assert set(got) == set(whole)
        wrong = [name for name in got if not np.array_equal(got[name], whole[name][..., rows, cols], equal_nan=False)]
        assert not wrong, (k, wrong)
    assert solved < sum(s.cnx * s.cny for s in specs), "no row was handed on"
