"""The chemistry's aerosol together with that of ``aer_opt``, against WRF 4.6.1's own lines.

THE BREAKAGE THIS PREVENTS: ``aer_ra_feedback = 1`` with ``aer_opt`` was refused although WRF runs it; and of two aerosols
in one call one would replace the other without a word in every layer, not only where WRF does.
"""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import requires_gpu
from test_chem_radiation_config import config

REFERENCE = Path(__file__).parents[1] / "tools" / "chem_over_aer_opt_wrf461_oracle" / "reference.bin"
NC, NZ, NB = 9, 12, 14


def _reference():
    """What run_over.F90 wrote, each array (column, layer, ...) as Fortran has it."""
    words, at, out = np.fromfile(REFERENCE, "<f4"), 0, {}
    for name in ("tau", "ssa", "asm"):
        for wave in (300, 400, 600, 999):
            out[f"{name}{wave}"], at = words[at:at + NC * NZ].reshape((NC, NZ), order="F"), at + NC * NZ
    for name in ("tau", "ssa", "asm"):
        size = NC * NZ * NB
        out["other_" + name], at = words[at:at + size].reshape((NC, NZ, NB), order="F"), at + size
    for name in ("tau", "ssa", "asm"):
        size = NC * (NZ + 1) * NB
        out["both_" + name], at = words[at:at + size].reshape((NC, NZ + 1, NB), order="F"), at + size
    assert at == words.size
    return out


def _chemistry(ref):
    import cupy as cp
    return [cp.asarray(np.stack([ref[f"{name}{wave}"].T for wave in (300, 400, 600, 999)])[:, :, None, :].copy())
            for name in ("tau", "ssa", "asm")]


def _same_words(ours, theirs):
    ours = np.ascontiguousarray(ours.get())
    np.testing.assert_array_equal(ours.view(np.uint32), np.ascontiguousarray(theirs, np.float32).view(np.uint32))


@pytest.mark.parametrize("variant", ["rrtmg_legacy", "rte-rrtmgp"])
@pytest.mark.parametrize("aer_opt", [1, 2, 3])
def test_both_aerosols_are_accepted(variant, aer_opt):
    from gpuwm.config import validate_chem_config
    validate_chem_config(config(aer_opt=aer_opt, ra_rrtmg_variant=variant))


def test_beside_the_climatology_the_shortwave_takes_no_chemistry():
    from gpuwm.core.chem_radiation import OverOther, shortwave
    chemistry = object()
    assert shortwave(chemistry, None) is chemistry and shortwave(None, SimpleNamespace(option=2)) is None
    assert shortwave(chemistry, SimpleNamespace(option=1)) is None
    for option in (2, 3):
        both = shortwave(chemistry, SimpleNamespace(option=option))
        assert isinstance(both, OverOther) and both.chemistry is chemistry and both.other.option == option


def test_the_reference_reaches_every_case():
    ref = _reference()
    other, both = ref["other_tau"], ref["both_tau"][:, :NZ]
    kept = np.all(both == other, axis=2)
    assert kept[0].all() and not kept[1].any()              # no chemistry at all, chemistry in every layer
    assert kept[2].tolist() == [False] * 5 + [True] * 7     # in the lower layers only
    assert kept[8].tolist() == [True] * 3 + [False] * 6 + [True] * 3      # at the threshold, above it, on one side of it
    for column in (5, 6):                                   # the limit, from the chemistry's part and from the other's
        assert abs(both[column].sum(axis=0) - 6.0).min() < 1.0e-5
    assert not ref["both_tau"][:, NZ].any()


@pytest.mark.gpu
@requires_gpu
def test_the_older_radiation_joins_them_as_wrf():
    import cupy as cp
    from gpuwm.core.chem_optics import rrtmg_sw_bands
    ref = _reference()
    over = {name: cp.asarray(ref["other_" + name].transpose(1, 2, 0)[:, :, None, :].copy()) for name in ("tau", "ssa", "asm")}
    before = {name: value.copy() for name, value in over.items()}
    bands = rrtmg_sw_bands(*_chemistry(ref), over=over)
    for name in ("tau", "ssa", "asm"):
        _same_words(bands[name][:, :, 0, :], ref["both_" + name][:, :NZ].transpose(1, 2, 0))
        cp.testing.assert_array_equal(over[name], before[name])


@pytest.mark.gpu
@requires_gpu
def test_the_default_radiation_joins_them_as_wrf():
    """The chemistry's own bands of the default radiation differ from WRF's; how the two are joined does not."""
    import cupy as cp
    from gpuwm.core.chem_optics import rrtmg_sw_bands
    from gpuwm.core.chem_radiation import OverOther
    ref = _reference()
    chemistry = _chemistry(ref)
    columns = np.array([0, 1, 2, 3, 4, 6, 7, 8])            # without the one whose chemistry alone is over the limit
    mine = rrtmg_sw_bands(*chemistry)

    def with_top(value, neutral):
        out = cp.full((len(columns), NZ + 1, NB), neutral, cp.float32)
        out[:, :NZ] = value
        return out
    alone = tuple(with_top(mine[name][:, :, 0, :].transpose(2, 0, 1)[columns], 0.0) for name in ("tau", "ssa", "asm"))
    under = tuple(with_top(cp.asarray(ref["other_" + name][columns]), neutral)
                  for name, neutral in (("tau", 0.0), ("ssa", 1.0), ("asm", 0.0)))
    state = SimpleNamespace(chem=SimpleNamespace(gocart_optics_tauaer=chemistry[0]))
    chem = SimpleNamespace(modern=lambda *_: alone, ctx=SimpleNamespace(state=state),
                           selected=lambda value, take: cp.ascontiguousarray(value.reshape(NZ, -1)[:, take]).reshape(NZ, 1, -1))
    joined = OverOther(chem, SimpleNamespace(modern=lambda *_: under)).modern(columns, NZ + 1, "sw")
    for value, name in zip(joined, ("tau", "ssa", "asm")):
        _same_words(value, ref["both_" + name][columns])
