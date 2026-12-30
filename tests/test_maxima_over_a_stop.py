"""The maxima between two history files go on over a stop.

THE BREAKAGE: a nest that ended between two history files wrote one more file, which set its maxima (updraft helicity,
gusts, hail, lightning) to zero before the checkpoint.  Carried on, its next file showed the maxima since the stop.
"""
from types import SimpleNamespace

import pytest

from gpuwm.core import uh_diag
from gpuwm.offline_child_resume import maxima_begin_anew


def _state(**own):
    return SimpleNamespace(existing_scratch=lambda slot: None, **own)


def test_the_maxima_count_from_the_last_file_that_was_due():
    state = _state(elapsed_seconds=0.0, domain_start_offset=300.0)
    assert uh_diag.maxima_since(state) == 300.0                  # before the first file: the domain's own start
    state.elapsed_seconds = 600.0
    uh_diag.reset_up_heli_max(state)
    state.elapsed_seconds = 755.0
    assert uh_diag.maxima_since(state) == 600.0


def test_a_split_domain_holds_it_for_every_window():
    from gpuwm.core.streaming import StreamedDomain
    whole = _state(elapsed_seconds=600.0)
    uh_diag.reset_up_heli_max(whole)
    whole.elapsed_seconds = 660.0
    split = StreamedDomain(SimpleNamespace(), None, state=whole, scalars={"elapsed_seconds": 660.0})
    assert split.maxima_since == uh_diag.maxima_since(whole) == 600.0
    split.scalars["elapsed_seconds"] = 900.0                     # the domain's clock, not the start state's
    uh_diag.maxima_begin(whole)
    assert split.maxima_since == uh_diag.maxima_since(whole) == 900.0
    assert StreamedDomain(SimpleNamespace(), None, state=None, scalars={"domain_start_offset": 300.0}).maxima_since == 300.0


def test_a_checkpoint_says_it_and_one_without_is_read():
    key = uh_diag.MAXIMA_SINCE_HEADER_KEY
    assert uh_diag.maxima_since_of({key: 600.0}) == 600.0
    assert uh_diag.maxima_header(SimpleNamespace(nwp_diagnostics=1), 600.0) == {key: 600.0}
    assert uh_diag.maxima_header(SimpleNamespace(nwp_diagnostics=1), None) == {}
    assert uh_diag.maxima_header(SimpleNamespace(nwp_diagnostics=0), 600.0) == {}   # such a checkpoint keeps its bytes
    assert uh_diag.maxima_since_of({}) is None and uh_diag.maxima_since_of({key: None}) is None
    state = _state(elapsed_seconds=755.0)
    uh_diag.set_maxima_since(state, uh_diag.maxima_since_of({}))
    assert uh_diag.maxima_since(state) is None                   # not known, and not made up
    uh_diag.maxima_begin(state)
    assert uh_diag.maxima_since(state) == 755.0


@pytest.mark.parametrize("step,ended,config,header,anew", [
    (110, 55.0, {}, {}, True),
    (600, 300.0, {}, {}, False),                                 # the last file was due
    (110, 7200.0, {}, {}, False),                                # broken off: its checkpoint held them
    (110, 55.0, {"nwp_diagnostics": 0, "enable_severe_diagnostics": False}, {}, False),
    (110, 55.0, {}, {"maxima_since_seconds": 0.0}, False)])
def test_the_run_names_what_an_older_checkpoint_lost(step, ended, config, header, anew):
    header = {"elapsed_seconds": step * 0.5, **header,
              "config": {"run_seconds": ended, "nwp_diagnostics": 1, "enable_severe_diagnostics": True, **config}}
    assert maxima_begin_anew(header, step, 600) is anew


def test_both_loops_reset_them_for_a_due_file_alone():
    """The two loops that write a file at their last step; what the nest's gives is run on a card."""
    import inspect
    from gpuwm import offline_child_run, runtime
    nest = inspect.getsource(offline_child_run)
    at = nest.index("reset_up_heli_max(child)")
    assert "if count % output_steps == 0:" in nest[at - 200:at]
    one = inspect.getsource(runtime.integrate_prepared_case)
    at = one.rindex("reset_up_heli_max(state)")
    assert "if quicklook is None and of_the_interval:" in one[at - 160:at]
    asked = one[one.index("of_the_interval = history_output_due("):]
    assert "final_outer_step" not in asked[:asked.index("**cadence_change)")]
    from gpuwm.runtime import history_output_due
    assert history_output_due(109, 600, final_outer_step=110) and not history_output_due(109, 600)


@pytest.mark.parametrize("strict", [True, False])
def test_a_file_beside_the_interval_leaves_no_reflectivity_of_its_own(monkeypatch, strict):
    """Strict numerics compute reflectivity at the steps of files alone, and REFD_MAX reads the last one between them."""
    import numpy as np
    from gpuwm import numerics
    from gpuwm.core.nwp_diagnostics import held_reflectivity, reflectivity_beside, reflectivity_due
    monkeypatch.setattr(numerics, "strict_promised", lambda: strict)
    cfg = SimpleNamespace(nwp_diagnostics=1, gsd_diagnostics=0, do_radar_ref=0, mp_physics=8)
    refl = np.full((3, 2, 2), 40.0, np.float32)
    state = SimpleNamespace(existing_scratch=lambda slot: refl if slot == "refl_10cm" else None)
    assert reflectivity_due(cfg, True, True) is True and reflectivity_due(cfg, False, False) is False
    beside = reflectivity_due(cfg, True, False)
    held, put_back = held_reflectivity(state, beside), reflectivity_beside(state, beside)
    refl[:] = 55.0                                               # what microphysics finds for that file
    if strict:
        put_back()
        assert beside and beside is not True and (held == 40.0).all() and (refl[0] == 40.0).all()
    else:                                                        # computed at every step: the same step as ever
        assert beside is True and held is None and put_back is None
    assert held_reflectivity(state, True) is None and reflectivity_beside(state, True) is None
