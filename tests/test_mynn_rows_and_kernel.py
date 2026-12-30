"""The boundary layer's kernel and the work rows it is given come from one answer.

THE BREAKAGE THIS PREVENTS: the plumes of the fused MYNN march in registers and take a work array of one word; those of
the ordinary kernel write 80 rows a column.  A kept ordinary kernel with the fused launcher's one word wrote past the end
of the array (CUDA_ERROR_ILLEGAL_ADDRESS, or other numbers without a word).
"""
from __future__ import annotations

import numpy as np
import pytest

from gpuwm.core import arwen_plus, mynn_pbl_gpu, regional_speed, settled

FORM = ("ARWEN_PLUS_MYNN", 1)
ASKED = ("mynn_dmp_mf_columns", "gsd_41", (49, 1, 512))


@pytest.fixture
def loader(monkeypatch):
    """The kernel loader stands in as the defines it is asked for; a card is there, so the answers are kept."""
    monkeypatch.setenv("ARWEN_PLUS", "1")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.setattr("gpuwm.numerics._mode", None)
    monkeypatch.setattr(regional_speed, "fast_libm_enabled", lambda mode=None: True)
    monkeypatch.setattr(settled, "card", lambda: 0)
    monkeypatch.setattr(arwen_plus, "card", lambda: 0)
    monkeypatch.setattr(arwen_plus, "_RUN_OFF", frozenset())
    monkeypatch.setattr(mynn_pbl_gpu, "get_kernel_int_defines", lambda name, func, defines, shape=(): defines)
    settled.forget()
    yield mynn_pbl_gpu.mynn_pbl_kernel
    settled.forget()


def test_a_second_forecast_in_the_process_does_not_get_the_kernel_of_the_first(loader):
    """The first forecast has a domain that turns the part off; the word of ARWEN_PLUS stays the same."""
    arwen_plus._hold(off={"ARWEN_PLUS_MYNN"})
    assert not arwen_plus.on("ARWEN_PLUS_MYNN") and FORM not in loader(*ASKED, mynn_column_mass=True)
    arwen_plus._hold(off=())
    assert arwen_plus.on("ARWEN_PLUS_MYNN") and FORM in loader(*ASKED, mynn_column_mass=True)
    arwen_plus._hold(off={"ARWEN_PLUS_MYNN"})
    assert FORM not in loader(*ASKED, mynn_column_mass=True)


def test_a_price_taken_in_between_changes_nothing(loader):
    assert FORM in loader(*ASKED)
    before = arwen_plus._RUN_OFF
    arwen_plus._hold(off={"ARWEN_PLUS_MYNN"})
    assert FORM not in loader(*ASKED)
    arwen_plus._hold(off=before)
    assert FORM in loader(*ASKED)


def test_the_launcher_hands_its_choice_to_the_loader(loader):
    """What the launcher chose its rows for holds, whatever the run is said to have settled on."""
    for off in ((), ("ARWEN_PLUS_MYNN",)):
        arwen_plus._hold(off=off)
        assert FORM in loader(*ASKED, fused=True) and FORM not in loader(*ASKED, fused=False)


def test_the_fused_launcher_asks_for_its_own_form():
    from pathlib import Path

    from gpuwm.core import arwen_plus_mynn
    text = Path(arwen_plus_mynn.__file__).read_text(encoding="utf-8")
    assert text.count("g.mynn_pbl_kernel(") == 1 and 'g.mynn_pbl_kernel(name, "gsd_41", shape, fused=True, **kw)' in text


def test_a_work_array_that_is_too_small_stops_with_a_sentence():
    """The last look before a launch: the rows a kernel needs against those the state holds."""
    from gpuwm.core.mynn_pbl_scratch import MynnPblScratch
    work = MynnPblScratch.__new__(MynnPblScratch)
    work._buffers, work._lazy, work._chunk, work._nz = {"mynn_pbl_plume_work": np.zeros(1, "f4")}, False, 512, 49
    with pytest.raises(ValueError, match="holds 1 values, this call needs 2048000"):
        work.one("mynn_pbl_plume_work", (512, 80 * 50))
