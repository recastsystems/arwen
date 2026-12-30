"""WSM3 (mp=3), WDM5 (14), WDM7 (26) and UDM (27) at a mixed nest edge.

A nest could not use one of them under a parent of another scheme, nor the
other way round: "ported and runs, but it has no defined cross-scheme entry
mapping".  WRF has no rule to port (it gives every domain the scheme of the
innermost one, module_check_a_mundo.F:774-790).  WDM5, WDM7 and UDM take the
edge of WDM6, whose three numbers they hold; WSM3 takes the phase split of
its own radii (module_mp_wsm3.F:172-180).
"""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.config import RunConfig
from gpuwm.core import microphysics_transition as mt
from gpuwm.core.microphysics_transition import (
    PORTED_MP_PHYSICS, mixed_edge_entry_note, resolve_microphysics_transition,
    resolve_reverse_microphysics_transition)

NEW = (3, 14, 26, 27)
FAMILY = (14, 16, 26, 27)
#: The partners these four joined.  Later ones are appended behind them.
PARTNERS = PORTED_MP_PHYSICS[:PORTED_MP_PHYSICS.index(27) + 1] if 27 in PORTED_MP_PHYSICS else ()
EDGES = sorted({pair for new in NEW for other in PARTNERS if other != new
                for pair in ((new, other), (other, new))})
ICE = ("qi", "qs", "qg", "qh")


def _run(mp, *, nested=False, **extra):
    return RunConfig(nx=16, ny=16, nz=4, dx=3000.0, dy=3000.0, ztop=10000.0,
                     dt=3.0, run_seconds=9.0, moist=True, moist_cq=True,
                     mp_physics=mp, nested=nested, **extra)


def _edge(source, target, **extra):
    return resolve_microphysics_transition(
        _run(source), _run(target, nested=True, **extra))


def test_every_edge_of_the_four_resolves_both_ways():
    assert PORTED_MP_PHYSICS[16:20] == NEW
    assert len(EDGES) == 2 * (4 * 16) + 4 * 3
    for source, target in EDGES:
        assert _edge(source, target).mixed
        back = resolve_reverse_microphysics_transition(
            _run(source), _run(target, nested=True))
        assert (back.source_mp_physics, back.target_mp_physics) == (target, source)


def test_no_field_code_moved_and_none_was_added():
    before = [name for mp in PORTED_MP_PHYSICS[:16] for name in mt._TARGET_FIELDS[mp]]
    codes = {name: code for code, name in enumerate(dict.fromkeys(before))}
    assert {name: mt._EDGE_FIELD_CODES[name] for name in codes} == codes
    assert {name for mp in NEW for name in mt._TARGET_FIELDS[mp]} <= set(codes)


@pytest.mark.parametrize("target", (14, 26, 27))
def test_a_wdm_family_child_enters_as_wdm6_does(target):
    rows = {row["target_field"]: row for row in _edge(
        6, target, wdm6_ccn_conc=2.0e8).species_actions()}
    assert rows["nn"]["seeded_value"] == 2.0e8
    assert rows["nc"]["seeded_value"] == 0.0
    assert rows["nr"]["reason"] == "number_of_the_same_rain_mass_at_a_thompson_edge"


@pytest.mark.parametrize("source", FAMILY)
@pytest.mark.parametrize("target", FAMILY)
def test_the_family_hands_its_three_numbers_over(source, target):
    if source == target:
        return
    contract = _edge(source, target)
    assert [contract.number_source(name) for name in ("nn", "nc", "nr")] == ["nn", "nc", "nr"]
    exact = _edge(source, target, hydrometeor_handover_numbers=False)
    assert [exact.number_source(name) for name in ("nn", "nc", "nr")] == [None] * 3


def test_the_receipt_names_where_every_mass_goes():
    def named(source, target):
        return {(row["source_field"], row["target_field"], row["reason"])
                for row in _edge(source, target).species_actions()}

    into = named(18, 3)
    assert {("qi", "qc", "joins_wsm3_cloud"), ("qh", "qr", "joins_wsm3_precipitation")} <= into
    out = named(3, 8)
    assert {("qc", "qi", "wsm3_condensate_below_0C"),
            ("qr", "qs", "wsm3_condensate_below_0C"),
            ("qr", "qr", "wsm3_condensate_at_or_above_0C")} <= out
    assert ("qc", None, "wsm3_ice_below_0C_has_no_class_in_the_target") in named(3, 1)
    for source, target in EDGES:
        dropped = {row["source_field"] for row in _edge(source, target).species_actions()
                   if row["action"] == "dropped"} & {"qv", "qc", "qr", *ICE}
        assert not dropped or target == 1, (source, target, dropped)


def test_the_log_line_says_which_rule_an_edge_took():
    assert "module_mp_wsm3.F:172-180" in mixed_edge_entry_note(_edge(8, 3))
    assert "WSM3 parent" in mixed_edge_entry_note(_edge(3, 8))
    both = mixed_edge_entry_note(_edge(3, 14))
    assert "WDM5 child" in both and "WSM3 parent" in both
    assert mixed_edge_entry_note(_edge(8, 6)) is None


def test_a_downscaled_child_reads_and_leaves_these_parents():
    from gpuwm import offline_child as oc

    assert {3, 14, 26} <= oc.PARENT_SCHEME_CONTRACT
    for mp in (14, 26):
        table = oc._scheme_wrf_to_state(mp)
        assert set(oc._transported_source_fields(mp)) <= set(table.values())
    five = frozenset({"QVAPOR", "QCLOUD", "QRAIN", "QICE", "QSNOW", "QNCCN", "QNCLOUD", "QNRAIN"})
    assert oc._infer_mp_physics(five, source_kind="wrf") == 14
    assert oc._infer_mp_physics(five | {"QGRAUP"}, source_kind="wrf") == 16
    assert oc._infer_mp_physics(five | {"QGRAUP", "QHAIL"}, source_kind="wrf") is None


# -- on the card ---------------------------------------------------------

SHAPE = (3, 6, 7)
SEED = 20261230


def _parent(mp, *, theta_m=0):
    import cupy as cp

    rng = np.random.default_rng(SEED)
    planes = {"qv": rng.uniform(1.0e-3, 1.0e-2, SHAPE)}
    for name in ("qc", "qr", *ICE):
        planes[name] = rng.uniform(1.0e-7, 2.0e-3, SHAPE) * (rng.random(SHAPE) > 0.3)
    p = np.linspace(9.0e4, 4.0e4, SHAPE[0])[:, None, None] * np.ones(SHAPE)
    # Temperatures on both sides of 0 C in every layer.
    t = rng.uniform(263.0, 283.0, SHAPE)
    theta = t / (p / 1.0e5) ** (287.0 / 1004.5)
    if theta_m:
        theta = theta * (1.0 + 461.6 / 287.0 * planes["qv"])
    state = {"alt": 1.0 / rng.uniform(0.5, 1.2, SHAPE), "p": p,
             "thp": theta - 300.0}
    state.update({name: planes[name] for name in mt._MASS_FIELDS[mp]})
    for name in mt._MOMENT_FIELDS[mp]:
        state[name] = rng.uniform(1.0e2, 1.0e5, SHAPE) * (rng.random(SHAPE) > 0.2)
    if mp == 50:
        state["qir"] = state["qi"] * rng.uniform(0.0, 1.0, SHAPE)
        state["qib"] = state["qir"] / 300.0
    out = {name: cp.asarray(value, dtype=cp.float32) for name, value in state.items()}
    out["thb"] = cp.full(SHAPE[0], 300.0, dtype=cp.float32)
    out["mub2d"] = cp.full(SHAPE[1:], 9.0e4, dtype=cp.float32)
    out["mup"] = cp.full(SHAPE[1:], 1.0e2, dtype=cp.float32)
    out["c1h"] = cp.asarray([0.9, 0.7, 0.5], dtype=cp.float32)
    out["c2h"] = cp.asarray([1.0, 2.0, 3.0], dtype=cp.float32)
    return SimpleNamespace(use_theta_m=theta_m, **out)


def _launch(contract, state, field, *, coupled=False):
    import cupy as cp

    out = cp.full(tuple(state.qv.shape), np.nan, dtype=cp.float32)
    mt.launch_microphysics_edge_field(contract, state, field, out=out, coupled=coupled)
    return cp.asnumpy(out)


def _host(state, name):
    import cupy as cp
    return cp.asnumpy(getattr(state, name))


def _cold(state):
    """Below 0 C, from the state's own words and well clear of rounding."""
    theta = 300.0 + _host(state, "thp").astype(np.float64)
    if state.use_theta_m:
        theta = theta / (1.0 + 461.6 / 287.0 * _host(state, "qv").astype(np.float64))
    from gpuwm.core import constants as c
    t = theta * (_host(state, "p").astype(np.float64) / c.P0) ** c.RCP
    assert (np.abs(t - 273.15) > 1.0e-3).all()
    return t < 273.15


@pytest.mark.gpu
@pytest.mark.parametrize("theta_m", (0, 1))
def test_a_wsm3_parents_cold_masses_are_ice_and_snow(theta_m):
    state = _parent(3, theta_m=theta_m)
    cold = _cold(state)
    assert cold.any() and not cold.all()
    contract = _edge(3, 6)
    qc, qr = _host(state, "qc"), _host(state, "qr")
    want = {"qv": _host(state, "qv"), "qc": np.where(cold, 0, qc), "qr": np.where(cold, 0, qr),
            "qi": np.where(cold, qc, 0), "qs": np.where(cold, qr, 0), "qg": np.zeros_like(qc)}
    for name, value in want.items():
        np.testing.assert_array_equal(_launch(contract, state, name), value, err_msg=name)


@pytest.mark.gpu
def test_the_phase_turns_at_the_word_of_wsm3():
    """273.15 K is water, the next word below it is ice (``t.ge.t0c``)."""
    import cupy as cp
    from gpuwm.core import constants as c

    state = _parent(3)
    edge = np.float32(273.15)
    ladder = np.array([edge, np.nextafter(edge, np.float32(0)), np.nextafter(edge, np.float32(999))])
    state.p = cp.full(SHAPE, np.float32(c.P0))
    state.thb = cp.zeros(SHAPE[0], dtype=cp.float32)
    state.thp = cp.asarray(np.resize(ladder, SHAPE), dtype=cp.float32)
    cold = np.resize(ladder, SHAPE) < edge
    np.testing.assert_array_equal(
        _launch(_edge(3, 6), state, "qi"), np.where(cold, _host(state, "qc"), 0))


@pytest.mark.gpu
@pytest.mark.parametrize("source", (6, 18, 8, 16, 24))
def test_a_wsm3_child_takes_all_cloud_and_all_precipitation(source):
    state = _parent(source)
    held = {name: _host(state, name) if name in mt._MASS_FIELDS[source]
            else np.zeros(SHAPE, np.float32) for name in ("qc", "qr", *ICE)}
    contract = _edge(source, 3)
    np.testing.assert_array_equal(_launch(contract, state, "qc"), held["qc"] + held["qi"])
    np.testing.assert_array_equal(
        _launch(contract, state, "qr"),
        (held["qr"] + held["qs"]) + (held["qg"] + held["qh"]))


@pytest.mark.gpu
@pytest.mark.parametrize("target", (14, 26, 27))
@pytest.mark.parametrize("source", (8, 10, 6, 18, 50, 3))
def test_the_numbers_of_the_family_are_the_wdm6_edges(source, target):
    state = _parent(source)
    for coupled in (False, True):
        for name in ("nn", "nc", "nr"):
            np.testing.assert_array_equal(
                _launch(_edge(source, target), state, name, coupled=coupled),
                _launch(_edge(source, 16), state, name, coupled=coupled), err_msg=name)


@pytest.mark.gpu
@pytest.mark.parametrize("source,target", [(a, b) for a in FAMILY for b in FAMILY if a != b])
def test_the_family_carries_word_for_word(source, target):
    state = _parent(source)
    for name in ("nn", "nc", "nr"):
        np.testing.assert_array_equal(
            _launch(_edge(source, target), state, name), _host(state, name), err_msg=name)


@pytest.mark.gpu
@pytest.mark.parametrize("source,target", EDGES)
def test_an_edge_keeps_the_water_and_is_finite(source, target):
    """All water of the parent is in the child, whatever it is called there.

    Kessler (mp=1) has no ice and drops it, as from every parent.
    """
    state = _parent(source)
    contract = _edge(source, target)
    fields = {name: _launch(contract, state, name) for name in mt.transition_target_fields(contract)}
    for name, value in fields.items():
        assert np.isfinite(value).all() and (value >= 0).all(), name
    held = sum(_host(state, name).astype(np.float64) for name in mt._MASS_FIELDS[source])
    given = sum(fields[name].astype(np.float64) for name in mt._MASS_FIELDS[target])
    if target == 1:
        lost = sum(_host(state, name).astype(np.float64) for name in ICE if name in mt._MASS_FIELDS[source])
        if source == 3:
            lost = np.where(_cold(state), _host(state, "qc").astype(np.float64) + _host(state, "qr"), 0.0)
        given = given + lost
    np.testing.assert_allclose(given, held, rtol=3.0e-7)


@pytest.mark.gpu
@pytest.mark.parametrize("source,target", [
    (3, 8), (3, 18), (3, 50), (3, 9), (3, 13), (3, 14), (18, 3), (50, 3), (26, 14), (8, 27), (16, 26)])
def test_a_window_gives_the_words_of_the_whole(source, target):
    state = _parent(source)
    contract = _edge(source, target)
    cut = (slice(1, 5), slice(2, 6))
    window = mt.transition_source_window(state, cut)
    for name in mt.transition_target_fields(contract):
        for coupled in (False, True):
            if name == "rimi":
                continue        # a column diagnostic: windows hold whole columns too
            np.testing.assert_array_equal(
                _launch(contract, window, name, coupled=coupled),
                _launch(contract, state, name, coupled=coupled)[(slice(None),) + cut], err_msg=name)


@pytest.mark.gpu
def test_an_edge_out_of_wsm3_names_the_plane_it_misses():
    state = _parent(3)
    state.p = None
    with pytest.raises(ValueError, match="temperature and needs the parent's p"):
        _launch(_edge(3, 6), state, "qi")


@pytest.mark.gpu
@pytest.mark.parametrize("target", (3, 4, 13, 14))
@pytest.mark.parametrize("source", [mp for mp in mt.PORTED_MP_PHYSICS
                                    if mp not in mt._P3_FAMILY and mp not in mt._FERRIER_RIME])
def test_the_start_from_an_analysis_joins_as_the_edge_does(source, target, monkeypatch):
    """gpuwm.ingest.start_classes sums the classes on the processors, too.

    The edge of a scheme with one ice also divides it by the rime, which no
    analysis holds."""
    from gpuwm.ingest import start_classes as sc

    monkeypatch.setattr(sc, "KEEPS_THE_EARLIER_START", ())
    classes = sc.start_classes_of(_run(source), _run(target, nested=True))
    if classes is None:
        lost = set(mt._MASS_FIELDS[source]) - set(mt._MASS_FIELDS[target])
        assert source in (target, 3) or not lost
        return
    state = _parent(source)
    held = {name.upper(): _host(state, name) for name in mt._MASS_FIELDS[source]}
    joined = sc.join_classes(held, classes["joined"])
    assert set(joined) == set(classes["joined"])
    for name, value in joined.items():
        np.testing.assert_array_equal(
            value, _launch(_edge(source, target), state, name.lower()), err_msg=name)
