"""The start from an analysis of a nest with another scheme than its parent's.

Such a nest takes the classes its scheme lacks into those it has, as its edge
does (gpuwm.ingest.start_classes).  Every other domain starts as real.exe
starts it.
"""
from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.config import RunConfig
from gpuwm.core import microphysics_transition as mt
from gpuwm.ingest import start_classes as sc
from gpuwm.ingest.prepared_cache import (
    compare_prepared_domain_config,
    effective_prepared_domain_config, prepared_domain_config_identity)

import test_native_domain_artifacts as artifacts
import test_real_init as real_init


def _run(mp, *, nested=False):
    return RunConfig(nx=16, ny=16, nz=4, dx=3000.0, dy=3000.0, ztop=10000.0,
                     dt=3.0, run_seconds=9.0, moist=True, moist_cq=True,
                     mp_physics=mp, nested=nested)


def _joined(parent, child):
    row = sc.start_classes_of(_run(parent), _run(child, nested=True))
    return None if row is None else row["joined"]


@pytest.mark.parametrize("parent,child,joined", (
    (8, 3, {"QC": ["QI"], "QR": ["QS", "QG"]}),
    (18, 3, {"QC": ["QI"], "QR": ["QS", "QG", "QH"]}),
    (14, 3, {"QC": ["QI"], "QR": ["QS"]}),
    (8, 14, {"QS": ["QG"]}),
    (18, 14, {"QS": ["QG", "QH"]}),
    (26, 4, {"QS": ["QG", "QH"]}),
    # Every class is held, or the parent itself holds no more.
    (8, 26, None), (18, 27, None), (3, 14, None), (4, 14, None),
    # One ice class at the parent: the analysed ice goes into one class.
    (50, 3, {"QC": ["QI"]}), (50, 14, None),
    # One ice mass takes every frozen class.
    (8, 5, {"QI": ["QS", "QG"]}), (18, 15, {"QI": ["QS", "QG", "QH"]}),
    (18, 95, {"QS": ["QI", "QG", "QH"]}), (3, 95, {}), (95, 95, None),
    (18, 52, {"QI": ["QS", "QG", "QH"]}), (14, 50, {"QI": ["QS"]}), (51, 53, {}),
    # The same scheme, and a scheme without any ice.
    (3, 3, None), (14, 14, None), (8, 1, None),
))
def test_the_joins_are_those_of_the_edge(parent, child, joined):
    assert _joined(parent, child) == joined


def test_every_nest_that_lacks_a_class_starts_by_the_rule():
    assert sc.KEEPS_THE_EARLIER_START == ()


@pytest.mark.parametrize("child", (4, 13, 50))
def test_a_scheme_of_the_table_keeps_the_start_it_had(child, monkeypatch):
    monkeypatch.setattr(sc, "KEEPS_THE_EARLIER_START", (child,))
    assert _joined(8, child) is None and _joined(18, child) is None
    monkeypatch.setattr(sc, "KEEPS_THE_EARLIER_START", ())
    assert _joined(8, child) == ({"QI": ["QS", "QG"]} if child == 50 else {"QS": ["QG"]})


def test_the_schemes_that_could_be_mixed_before_are_the_first_of_the_list():
    assert sc._MIXED_BEFORE == mt.PORTED_MP_PHYSICS[:len(sc._MIXED_BEFORE)]


def _start(mp, start_classes=None, **extra):
    kwargs = {} if start_classes is None else {"start_classes": start_classes}
    result, _ = real_init._analyzed_hrrr_real_init(mp, init_kwargs=kwargs, **extra)
    return result


def _mass(result, *names):
    return sum(real_init._host_array(getattr(result.state, name)).astype(np.float64)
               for name in names)


SIX = ("qc", "qr", "qi", "qs", "qg")


@pytest.mark.parametrize("parent", (8, 18))
@pytest.mark.parametrize("child,held", ((3, ("qc", "qr")), (14, SIX[:4])))
def test_a_start_with_the_join_holds_the_water_of_the_analysis(parent, child, held):
    classes = sc.start_classes_of(_run(parent), _run(child, nested=True))
    whole = _mass(_start(parent), *SIX)
    joined, alone = _start(child, classes), _start(child)
    assert whole.sum() > 0
    np.testing.assert_allclose(_mass(joined, *held), whole, rtol=1.0e-5)
    # Without the join the loss is there to be seen.
    assert _mass(alone, *held).sum() < 0.8 * whole.sum()


@pytest.mark.parametrize("parent", (8, 18))
@pytest.mark.parametrize("child", (50, 51, 52, 53))
def test_a_p3_start_holds_the_rime_of_what_it_joined(parent, child, monkeypatch):
    monkeypatch.setattr(sc, "KEEPS_THE_EARLIER_START", ())
    parts = _start(parent)
    whole, snow, graupel = _mass(parts, *SIX), _mass(parts, "qs"), _mass(parts, "qg")
    started = _start(child, sc.start_classes_of(_run(parent), _run(child, nested=True)))
    np.testing.assert_allclose(_mass(started, "qc", "qr", "qi"), whole, rtol=1.0e-5)
    assert _mass(_start(child), "qc", "qr", "qi").sum() < 0.8 * whole.sum()
    some = _mass(started, "qi") > 1.0e-10
    assert some.any()
    np.testing.assert_allclose(_mass(started, "qir")[some], (snow + graupel)[some], rtol=1.0e-5)
    np.testing.assert_allclose(
        _mass(started, "qib")[some], (snow / 100.0 + graupel / 400.0)[some], rtol=1.0e-5)
    if child == 52:
        assert not _mass(started, "qi2", "qir2", "qib2").any()


@pytest.mark.parametrize("parent", (8, 18))
@pytest.mark.parametrize("child", (5, 15, 95))
def test_a_start_with_one_ice_mass_says_how_far_it_is_rimed(parent, child):
    classes = sc.start_classes_of(_run(parent), _run(child, nested=True))
    parts = _start(parent)
    whole = _mass(parts, *SIX)
    started = _start(child, classes)
    ice_name = classes["ice"].lower()
    ice = _mass(started, ice_name)
    np.testing.assert_allclose(_mass(started, "qc", "qr", ice_name), whole, rtol=1.0e-5)
    assert _mass(_start(child), "qc", "qr", ice_name).sum() < 0.8 * whole.sum()
    factor = 1.0 + (400.0 / 22.5 - 1.0) * _mass(parts, "qg") / np.where(ice > 0, ice, 1.0)
    assert factor.max() > 2.0
    if child == 15:
        np.testing.assert_allclose(_mass(started, "qrimef"), ice * factor, rtol=1.0e-5)
    else:
        np.testing.assert_allclose(
            _mass(started, mt._FERRIER_RIME[child]), factor, rtol=1.0e-5)
    if child == 95:
        # The scheme reads its first condensate from these, not from the masses.
        np.testing.assert_allclose(_mass(started, "qt"), whole, rtol=1.0e-5)
        some = ice > 1.0e-12
        np.testing.assert_allclose(
            (_mass(started, "f_ice_phy") * _mass(started, "qt"))[some], ice[some], rtol=1.0e-5)


def test_a_domain_without_the_keyword_starts_as_it_did():
    for name in ("qv", *SIX[:2]):
        np.testing.assert_array_equal(
            real_init._host_array(getattr(_start(3).state, name)),
            real_init._host_array(getattr(_start(3, {
                "parent_mp_physics": 8, "joined": {}}).state, name)))


def test_the_receipt_says_where_each_class_went():
    classes = sc.start_classes_of(_run(8), _run(3, nested=True))
    joined = _start(3, classes).hydrometeor_initialization
    alone = _start(3).hydrometeor_initialization
    assert {name: row["into"] for name, row in joined["joined_source_species"].items()} \
        == {"QI": "QC", "QS": "QR", "QG": "QR"}
    assert joined["discarded_source_species"] == {}
    assert joined["decoded_source_species"] == alone["decoded_source_species"]
    assert set(alone["discarded_source_species"]) == {"QI", "QS", "QG"}
    assert "joined_source_species" not in alone


def _experiment(parent_mp, child_mp):
    rows = [artifacts._domain(1, 0), artifacts._domain(2, 1)]
    rows = [replace(row, run=replace(row.run, mp_physics=mp))
            for row, mp in zip(rows, (parent_mp, child_mp))]
    return SimpleNamespace(domains=tuple(rows))


def _differs(stored, exp):
    """What the forecast compares for d02 before it reads a prepared start."""
    child = exp.domains[1]
    _, differing = compare_prepared_domain_config(
        effective_prepared_domain_config(stored),
        effective_prepared_domain_config(sc.nest_identity(
            prepared_domain_config_identity(child), exp, child)))
    return differing


def _stored_start(tmp_path, exp):
    initial, met, soil, static, _, grid = artifacts._inputs()
    initial.state.lateral_boundaries = None
    path = tmp_path / "d02"
    artifacts.write_native_domain_artifacts(
        path, domain=exp.domains[1], grid=grid, initial_result=initial, met=met,
        soil=soil, static_fields=static, boundaries=None,
        bridge_manifest_sha256="a" * 64, source_manifest_sha256="b" * 64,
        namelist_sha256="c" * 64, forcing_hours=(0, 1),
        source_identity={"source": "fixture"}, valid_time=datetime(2026, 7, 20),
        exp=exp)
    header = json.loads((path / "prepared-cache" / "header.json").read_text("utf-8"))
    return header["identity"]["domain_config"]


def test_a_start_prepared_under_one_parent_is_refused_under_another(tmp_path):
    stored = _stored_start(tmp_path, _experiment(8, 3))
    assert stored["start_classes"]["parent_mp_physics"] == 8
    assert _differs(stored, _experiment(8, 3)) == []
    assert _differs(stored, _experiment(18, 3))
    assert _differs(stored, _experiment(6, 3)) == ["start_classes.parent_mp_physics"]
    assert _differs(stored, _experiment(3, 3)) == ["start_classes"]


@pytest.mark.parametrize("parent,child", ((3, 3), (8, 8), (4, 4), (8, 26)))
def test_a_start_that_joins_nothing_reads_as_before(parent, child, tmp_path):
    exp = _experiment(parent, child)
    before = prepared_domain_config_identity(exp.domains[1])
    assert "start_classes" not in before
    assert _stored_start(tmp_path, exp) == before
    assert _differs(before, exp) == []


@pytest.mark.parametrize("child", (4, 13, 50))
def test_a_start_of_an_earlier_release_goes_on_serving_its_nest(child, tmp_path):
    """And so does a checkpoint of a run begun from it: the same comparison."""
    exp = _experiment(8, child)
    earlier = prepared_domain_config_identity(exp.domains[1])
    assert "start_classes" not in earlier
    assert _differs(earlier, exp) == []
    # A start with the rule is not one without it, and stays bound to its parent.
    stored = _stored_start(tmp_path, exp)
    assert _differs(stored, exp) == []
    assert _differs(stored, _experiment(6, child)) == ["start_classes.parent_mp_physics"]
    # Under a parent that takes a mixed nest only since the rule there is no earlier start.
    assert _differs(earlier, _experiment(26, child)) == ["start_classes"]


def test_a_start_prepared_before_the_rule_is_refused_where_it_acts():
    exp = _experiment(8, 3)
    assert _differs(prepared_domain_config_identity(exp.domains[1]), exp) == ["start_classes"]
