"""The bins of mp_physics = 30 and the record of the dry blocks in one step (gpuwm/core/scalar_pack.py), without a card.

THE BREAKAGE THIS PREVENTS (30 Dec 2026): the first stage of a step notes for each block of cells which species hold
nothing, one bit for a species in a word of 32.  Two changes met there, the notes for every scheme that rolls and the 157
species of the spectral bins: species 32 and up had no bit, counted as empty everywhere, and the second stage left them out.
"""
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.core import scalar_pack as pack

SHAPE = (12, 37, 45)


class _Array:
    """What the plan asks of an array of the card."""

    dtype, flags, nbytes = np.dtype(np.float32), SimpleNamespace(c_contiguous=True), 4 * int(np.prod(SHAPE))
    made = 0

    def __init__(self):
        type(self).made += 1
        self.shape, self.data = SHAPE, SimpleNamespace(ptr=4096 + self.nbytes * type(self).made)


class _State:
    has_msf, tke = True, None


def _step(count):
    """A state with ``count`` species, and their held rates."""
    names = [f"q{n}_" for n in range(count)]
    state = _State()
    state.p = _Array()
    for name in names:
        setattr(state, name, _Array())
        setattr(state, name + "0", _Array())
    return state, names, {name: _Array() for name in names}


@pytest.mark.parametrize("mp_physics, count, order, noted", [(30, 157, 3, False), (30, 157, 5, False), (18, 16, 3, True)])
def test_the_bins_step_without_notes_of_dry_blocks(monkeypatch, mp_physics, count, order, noted):
    from gpuwm.core import ad_seams, advection, arwen_plus, dycore_fast, launch_observer
    monkeypatch.setitem(__import__("sys").modules, "cupy", SimpleNamespace(ndarray=_Array))
    for owner, name, value in (
            (ad_seams, "HANDLER", None), (launch_observer, "OBSERVER", None), (advection, "vertical_orders", lambda cfg: (order, order)),
            (arwen_plus, "les_inner", lambda cfg: False), (arwen_plus, "moist_part", lambda part, cfg: True),
            (dycore_fast, "advection_enabled", lambda: True), (pack, "holds", lambda state, cfg: True),
            (pack, "activity_enabled", lambda state=None: True), (pack, "_exchange_after_first", lambda: False),
            (pack, "_stage_hook_installed", lambda: False), (pack, "_own_record", lambda *given: "notes")):
        monkeypatch.setattr(owner, name, value)
    state, names, held = _step(count)
    monkeypatch.setattr(pack, "_species", lambda state, cfg: [(name, True, 1) for name in names])
    cfg = SimpleNamespace(mp_physics=mp_physics, specified=True, nested=False, spec_zone=1, zadvect_implicit=0, km_opt=4)
    plan = pack.rolling_sources(state, cfg, held, 15.0)
    assert plan is not None and plan.noted == noted and plan.occupancy == ("notes" if noted else None)


@pytest.mark.parametrize("count", [16, 32, 33, 157])
def test_no_notes_are_read_for_more_species_than_a_word_has_bits(count):
    state, names, held = _step(count)
    nz, ny, nx = SHAPE
    words = np.zeros((5, (nx + 31) // 32 * ((ny + 7) // 8) * nz), np.uint32)
    arrays = [(name, getattr(state, name), getattr(state, name + "0")) for name in names]
    entry = (words, (SHAPE, {saved.data.ptr: bit for bit, (_, _, saved) in enumerate(arrays)},
                     {held[name].data.ptr: bit for bit, name in enumerate(names)}, False))
    plan = pack._RollingSources(held, arrays, 15.0)
    plan.occupancy = pack._OCC[state] = entry
    rows = [(live, saved, None, held[name], None, True, 1) for name, live, saved in arrays]
    assert pack._stage_map(state, plan, rows, SHAPE, True, None) is (entry if count <= 32 else None)
