"""Every field that a scheme's echo reads is laid on the slabs of a tiled run's first frame.

THE BREAKAGE THIS PREVENTS (30 Dec 2026): the first history frame of a ``[tiles]`` run diagnoses its reflectivity on slabs
that hold the fields named in ``gpuwm.core.refl.ANALYSIS_SLAB_FIELDS`` and no others. SBU-YLin's riming intensity (``rimi``)
was not named there, and every tiled run of ``mp_physics = 13`` stopped before its first step with "reflectivity lacks
SBU-YLin fields: rimi". P3 with two ice categories (52) and NTU (56) had stopped the same way before. Only the last test needs a card.
"""
import ast
import importlib
import inspect

import pytest

from conftest import requires_gpu
from gpuwm.core import refl

#: What a slab has beside its fields: its scratch memory, its dry theta and the flag that asks for it.
MADE_ON_THE_SLAB = {"scratch", "total_theta", "use_theta_m"}
#: The modules whose own ``reflectivity`` answers for a scheme (gpuwm.core.state_reflectivity.diagnose), and what each may
#: ask for and go without: NTU takes scratch memory where a slab has no ``w``, Fast SBM its bulk masses where it has no bins.
OWN_DIAGNOSTIC = {"fer_hires": set(), "ishmael": set(), "milbrandt2": set(), "moment_refl": {"fast_sbm_bins"},
                  "mp_column_schemes": set(), "ntu": {"w"}, "p3_device": set()}


def not_laid(names):
    return sorted(set(names) - set(refl.ANALYSIS_SLAB_FIELDS))


def read_from_the_state(function):
    """The names a function takes from ``state``: ``state.name``, ``getattr(state, "name")`` and ``field("name")``."""
    tree, names = ast.parse(inspect.getsource(function)), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "state":
            names.add(node.attr)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.args:
            at = {"getattr": 1, "field": 0}.get(node.func.id)
            named = node.args[at] if at is not None and len(node.args) > at else None
            if (isinstance(named, ast.Constant) and isinstance(named.value, str)
                    and (at == 0 or isinstance(node.args[0], ast.Name) and node.args[0].id == "state")):
                names.add(named.value)
    return names


@pytest.mark.parametrize("mp_physics", sorted(refl.REFL_10CM_INPUT_SPECIES))
def test_the_slabs_hold_what_the_scheme_reads(mp_physics):
    assert not_laid(refl.refl_10cm_input_species(mp_physics)) == []


def test_a_new_scheme_with_a_field_of_its_own_is_found(monkeypatch):
    monkeypatch.setitem(refl.REFL_10CM_INPUT_SPECIES, 99999, ("qv", "qr", "a_new_field"))
    assert not_laid(refl.refl_10cm_input_species(99999)) == ["a_new_field"]


@pytest.mark.parametrize("module", sorted(OWN_DIAGNOSTIC))
def test_the_slabs_hold_what_a_schemes_own_diagnostic_reads(module):
    own = importlib.import_module(f"gpuwm.core.{module}")
    names = read_from_the_state(own.reflectivity)
    if module == "moment_refl":
        names |= read_from_the_state(own._level)
    assert "p" in names
    assert not_laid(names - MADE_ON_THE_SLAB - OWN_DIAGNOSTIC[module]) == []


def test_the_slabs_hold_the_species_of_p3_and_ntu():
    from gpuwm.core.ntu import NTU_SPECIES
    from gpuwm.core.p3_tables import P3_TRANSPORT_FIELDS

    assert not_laid(NTU_SPECIES) == []
    for species in P3_TRANSPORT_FIELDS.values():
        assert not_laid(species) == []


def test_every_diagnostic_of_the_start_is_looked_at_here():
    """A scheme that is given a diagnostic of its own later must be added to the list above."""
    from gpuwm.core import state_reflectivity

    taken = {node.module.rsplit(".", 1)[-1] for node in ast.walk(ast.parse(inspect.getsource(state_reflectivity.diagnose)))
             if isinstance(node, ast.ImportFrom) and node.module != "gpuwm.core"
             and any(name.name == "reflectivity" for name in node.names)}
    assert taken | {"moment_refl"} == set(OWN_DIAGNOSTIC)


@pytest.mark.gpu
@requires_gpu
def test_a_streamed_first_frame_of_sbu_ylin_is_the_whole_domains():
    """Rain, snow and riming everywhere, on more rows than one slab has: the frame made slab by slab, word for word."""
    import numpy as np
    cp = pytest.importorskip("cupy")
    from gpuwm.wrf_exact import ENABLED as WRF_EXACT
    from tilestream import harness, physics_inventory

    cfg = harness.make_config(60, 140, 40, moist=True, mp_physics=13, ztop=20000.0, km_opt=4, sf_sfclay_physics=91)
    state, _ = physics_inventory.default_builder(cfg, 7)
    rng = np.random.default_rng(13)
    for name, top in (("qc", 1e-3), ("qr", 1e-3), ("qs", 1e-3), ("rimi", 0.8)):
        field = getattr(state, name)
        field[...] = cp.asarray(rng.uniform(0.0, top, field.shape).astype(field.dtype))
    slabs = refl.analysis_refl_10cm(state, array_module=np)
    whole = cp.asnumpy(refl.analysis_refl_10cm(state))
    assert slabs.tobytes() == whole.tobytes()
    assert bool(whole.max() > 0.0) != WRF_EXACT   # WRF's own start frame has no echo
