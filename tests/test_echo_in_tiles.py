"""The echo (REFL_10CM) of a domain in tiles is the whole domain's: which slot it comes from and what it reads, for every scheme.

THE BREAKAGE THIS PREVENTS (30 Dec 2026), both seen when every scheme was run whole and in tiles:

* ISHMAEL (``mp_physics = 55``) handed its echo over in a slot of its own. A domain in tiles carries the slot ``refl_10cm``
  and no other, so every file after the first held zeros for REFL_10CM without a word, and REFD_MAX, the GSD composites and a
  nest that follows an echo read the same zeros, in a whole run too.
* The one-moment NSSL choice (``mp_physics = 18`` with ``nssl_2moment_on = 0``) asked the slab of the first frame for heights
  and for the driver. Every ``[tiles]`` run of it stopped before its first step.
"""
import ast
import importlib
import inspect
import textwrap

import pytest

from conftest import requires_gpu
from gpuwm.core import refl
from test_analysis_slab_fields import MADE_ON_THE_SLAB, OWN_DIAGNOSTIC, not_laid

#: The sub-choices that change what a scheme's echo reads or how it is made, each beside its scheme's default.
SUB_CHOICES = (
    (6, dict(wsm6_hail_opt=1)), (16, dict(wdm6_hail_opt=1)), (10, dict(morr_rimed_ice=0)), (40, dict(morr_rimed_ice=0)),
    (97, dict(gsfcgce_hail=1)), (97, dict(gsfcgce_2ice=1)), (97, dict(gsfcgce_2ice=2)), (97, dict(gsfcgce_2ice=3)),
    (53, dict(p3_wet_ice_refl=1)), (8, dict(use_theta_m=1)), (55, dict(use_theta_m=1)),
    # Every NSSL choice the engine takes (gpuwm.core.nssl2_contract.PORTED_VARIANT_MODES), one-moment and two-moment.
    (18, dict(nssl_2moment_on=0)), (18, dict(nssl_2moment_on=0, nssl_ccn_on=0)), (18, dict(nssl_2moment_on=0, use_theta_m=1)),
    (18, dict(nssl_2moment_on=0, nssl_hail_on=0, nssl_density_on=0)),
    (18, dict(nssl_2moment_on=0, nssl_hail_on=0, nssl_density_on=0, nssl_ccn_on=0)),
    (18, dict(nssl_ccn_on=0)), (18, dict(nssl_hail_on=0)), (18, dict(nssl_hail_on=0, nssl_ccn_on=0)))


def _imported(function):
    """The names a function's own import lines and its module give it."""
    known = dict(vars(inspect.getmodule(function)))
    for node in ast.walk(ast.parse(textwrap.dedent(inspect.getsource(function)))):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("gpuwm"):
            for name in node.names:
                try:
                    source = importlib.import_module(node.module)
                    known[name.asname or name.name] = (getattr(source, name.name) if hasattr(source, name.name)
                                                       else importlib.import_module(f"{node.module}.{name.name}"))
                except ImportError:   # a module that needs a card to be imported
                    continue
    return known


def read_on_the_way(function, seen=None):
    """``{name: function}`` for every ``state.name`` read by ``function`` and by each function it hands its ``state`` to."""
    seen = {} if seen is None else seen
    if function in seen:
        return {}
    seen[function], names, known = True, {}, _imported(function)
    for node in ast.walk(ast.parse(textwrap.dedent(inspect.getsource(function)))):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "state":
            names[node.attr] = function.__qualname__
        if not isinstance(node, ast.Call):
            continue
        handed = [a for a in (*node.args, *(k.value for k in node.keywords)) if isinstance(a, ast.Name) and a.id == "state"]
        if not handed:
            continue
        if isinstance(node.func, ast.Name) and node.func.id == "getattr":
            if isinstance(node.args[1], ast.Constant):
                names[node.args[1].value] = function.__qualname__
            continue
        if isinstance(node.func, ast.Name):
            called = known.get(node.func.id)
        elif isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
            called = getattr(known.get(node.func.value.id), node.func.attr, None)
        else:
            called = None
        if inspect.isfunction(called) and called.__module__.startswith("gpuwm") and "state" in inspect.signature(called).parameters:
            names.update(read_on_the_way(called, seen))
    return names


def test_the_slabs_hold_all_that_is_read_on_the_way_to_an_echo():
    """Every branch of every sub-choice: what any function that is handed the slab takes from it."""
    from gpuwm.core.state_reflectivity import diagnose

    seen = {}
    names = read_on_the_way(diagnose, seen)
    assert {"_nssl_reflectivity", "compute_refl_10cm", "diagnose"} <= {f.__name__ for f in seen}
    assert "gpuwm.core.nssl1" in {f.__module__ for f in seen}
    without = MADE_ON_THE_SLAB | set().union(*OWN_DIAGNOSTIC.values()) | {"refl10cm_from_melting"}
    assert {name: names[name] for name in not_laid(set(names) - without)} == {}


def test_the_one_moment_nssl_radar_names_its_fields():
    from gpuwm.core import nssl1

    assert not_laid(nssl1.RADAR_FIELDS) == []
    assert set(nssl1.RADAR_FIELDS) <= set(nssl1.STATE_FIELDS)


def test_a_registered_column_scheme_writes_its_echo_where_it_is_read():
    from gpuwm.physics_registry import consumer_rows_by_selector

    rows = {mp: row for mp, row in consumer_rows_by_selector("microphysics", "native_column").items() if row}
    assert 55 in rows
    assert {mp: row["diagnostics"]["dbz"] for mp, row in rows.items() if "dbz" in row["diagnostics"]} == {55: "refl_10cm"}


def _schemes():
    from gpuwm.core.physics_inventory import REFL_10CM_MICROPHYSICS

    return [pytest.param(mp, choice, id=f"mp{mp}" + "".join(f"-{k}={v}" for k, v in choice.items()))
            for mp, choice in (*((mp, {}) for mp in REFL_10CM_MICROPHYSICS), *SUB_CHOICES)]


def test_every_nssl_choice_the_engine_takes_is_in_the_list():
    from gpuwm.core.nssl2_contract import PORTED_VARIANT_MODES, resolve_nssl2_mode

    modes = {resolve_nssl2_mode(**{k: v for k, v in choice.items() if k.startswith("nssl_")})
             for mp, choice in ((18, {}), *SUB_CHOICES) if mp == 18}
    assert {(m.two_moment, m.hail, m.predicted_ccn, m.density_moments, m.sixth_moments) for m in modes} == set(PORTED_VARIANT_MODES)

@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("mp_physics, choice", _schemes())
def test_the_echo_of_every_scheme_on_slabs_and_in_its_slot(mp_physics, choice):
    import numpy as np
    cp = pytest.importorskip("cupy")
    from gpuwm.core import microphysics
    from tilestream import harness, physics_inventory

    cfg = harness.make_config(24, 70, 40, moist=True, mp_physics=mp_physics, ztop=20000.0, km_opt=4, sf_sfclay_physics=91, **choice)
    state, _ = physics_inventory.default_builder(cfg, 7)
    rng = np.random.default_rng(13)
    for name in refl.ANALYSIS_SLAB_FIELDS[5:]:      # behind p, thb, thp, alt and qv: what falls, how many and how large
        field = getattr(state, name, None)
        if isinstance(field, cp.ndarray) and field.ndim == 3:
            number = name.startswith("n") or name in ("qnr", "qni", "qns", "qng", "qnh", "qccn", "qrcn", "qnin", "qdcn", "qtcn")
            top = 1e4 if number else 0.8 if name == "rimi" else 1e-6 if "vol" in name or name.startswith("qib") else 5e-4
            field[...] = cp.asarray(rng.uniform(0.1 * top, top, field.shape).astype(field.dtype))
    slabs = refl.analysis_refl_10cm(state, array_module=np)
    assert slabs.tobytes() == cp.asnumpy(refl.analysis_refl_10cm(state)).tobytes()
    microphysics.apply(state, cfg, float(cfg.dt), refl_10cm_due=True)
    handed, slot = refl.consume_refl_10cm(state), state.existing_scratch("refl_10cm")
    assert slot is not None and handed.shape == slot.shape and handed.data.ptr == slot.data.ptr
