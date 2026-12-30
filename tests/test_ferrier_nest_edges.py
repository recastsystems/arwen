"""Ferrier-Aligo (mp=5), its advected-rime form (15) and Eta Ferrier (95) at a
mixed nest edge.

A nest could not use one of them under a parent of another scheme, nor the
other way round.  WRF has no rule to port (it gives every domain the scheme of
the innermost one, module_check_a_mundo.F:774-790).  The three hold one ice
mass and a rime factor, and read the density of that ice off the factor
(module_mp_fer_hires.F:1693); the edge divides and joins by the same relation.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.config import RunConfig
from gpuwm.core import microphysics_transition as mt

NEW = (5, 15, 95)
PARTNERS = (mt.PORTED_MP_PHYSICS[:mt.PORTED_MP_PHYSICS.index(95) + 1]
            if 95 in mt.PORTED_MP_PHYSICS else ())
EDGES = sorted({pair for new in NEW for other in PARTNERS if other != new
                for pair in ((new, other), (other, new))})
ICE = ("qi", "qs", "qg", "qh")
SHAPE = (3, 6, 7)


def _run(mp, *, nested=False, **extra):
    return RunConfig(nx=16, ny=16, nz=4, dx=3000.0, dy=3000.0, ztop=10000.0,
                     dt=3.0, run_seconds=9.0, moist=True, moist_cq=True,
                     mp_physics=mp, nested=nested, **extra)


def _edge(source, target, **extra):
    return mt.resolve_microphysics_transition(
        _run(source), _run(target, nested=True, **extra))


def test_every_edge_of_the_three_resolves_both_ways():
    assert mt.PORTED_MP_PHYSICS[20:23] == NEW
    assert len(EDGES) == 2 * (3 * 20) + 3 * 2
    for source, target in EDGES:
        assert _edge(source, target).mixed
        back = mt.resolve_reverse_microphysics_transition(
            _run(source), _run(target, nested=True))
        assert (back.source_mp_physics, back.target_mp_physics) == (target, source)


def test_no_field_code_moved():
    before = [name for mp in mt.PORTED_MP_PHYSICS[:20] for name in mt._TARGET_FIELDS[mp]]
    codes = {name: code for code, name in enumerate(dict.fromkeys(before))}
    assert {name: mt._EDGE_FIELD_CODES[name] for name in codes} == codes
    assert [mt._EDGE_FIELD_CODES[name] for name in (
        "f_rimef", "qrimef", "qt", "f_ice_phy", "f_rain_phy", "f_rimef_phy")] == list(range(29, 35))


def test_the_receipt_drops_no_water():
    for source, target in EDGES:
        rows = _edge(source, target).species_actions()
        dropped = {row["source_field"] for row in rows if row["action"] == "dropped"}
        assert not dropped & {"qv", "qc", "qr", *ICE} or target == 1, (source, target, dropped)
        assert set(mt._TARGET_FIELDS[target]) <= {row["target_field"] for row in rows}


def test_the_state_a_scheme_hands_itself_is_no_edge_row_of_a_step():
    """WRF interpolates the rime factor and the fractions only where a domain
    is filled at once; the ring carries what it transports."""
    from gpuwm.core.nest_fields import nest_field_kinds
    assert mt.transition_state_fields(_edge(8, 5)) == ("f_rimef",)
    assert mt.transition_state_fields(_edge(8, 95)) == ("f_ice_phy", "f_rain_phy", "f_rimef_phy")
    assert mt.transition_state_fields(_edge(8, 15)) == ()
    assert mt.transition_state_fields(_edge(5, 8)) == ()
    for mp in NEW:
        assert not set(nest_field_kinds(_run(mp))) & set(mt._STATE_FIELDS.get(mp, ()))


def test_the_log_line_says_which_rule_an_edge_took():
    for mp in NEW:
        assert "rime factor" in mt.mixed_edge_entry_note(_edge(8, mp))
        assert "parent: of its one ice mass" in mt.mixed_edge_entry_note(_edge(mp, 8))


# -- on the card ---------------------------------------------------------

def _parent(mp, *, theta_m=0, rime=None):
    import cupy as cp

    rng = np.random.default_rng(20261230)
    planes = {"qv": rng.uniform(1.0e-3, 1.0e-2, SHAPE)}
    for name in ("qc", "qr", *ICE):
        planes[name] = rng.uniform(1.0e-7, 2.0e-3, SHAPE) * (rng.random(SHAPE) > 0.3)
    p = np.linspace(9.0e4, 4.0e4, SHAPE[0])[:, None, None] * np.ones(SHAPE)
    t = rng.uniform(233.0, 283.0, SHAPE)
    theta = t / (p / 1.0e5) ** (287.0 / 1004.5)
    if theta_m:
        theta = theta * (1.0 + 461.6 / 287.0 * planes["qv"])
    state = {"alt": 1.0 / rng.uniform(0.5, 1.2, SHAPE), "p": p, "thp": theta - 300.0}
    state.update({name: planes[name] for name in mt._MASS_FIELDS[mp]})
    for name in mt._MOMENT_FIELDS[mp]:
        state[name] = rng.uniform(1.0e2, 1.0e5, SHAPE) * (rng.random(SHAPE) > 0.2)
    factor = rng.uniform(1.0, 40.0, SHAPE) if rime is None else np.full(SHAPE, rime)
    if mp == 5:
        state["f_rimef"] = factor
    if mp == 15:
        state["qrimef"] = factor * state["qi"]
    if mp == 95:
        state.update(f_rimef_phy=factor, f_ice_phy=rng.random(SHAPE), f_rain_phy=rng.random(SHAPE))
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


def _all(contract, state):
    return {name: _launch(contract, state, name) for name in mt.transition_target_fields(contract)}


@pytest.mark.gpu
@pytest.mark.parametrize("theta_m", (0, 1))
@pytest.mark.parametrize("source,target", EDGES)
def test_an_edge_keeps_the_water_and_is_finite(source, target, theta_m):
    """Kessler (mp=1) has no ice and drops it, as from every parent."""
    state = _parent(source, theta_m=theta_m)
    fields = _all(_edge(source, target), state)
    for name, value in fields.items():
        assert np.isfinite(value).all() and (value >= 0).all(), name
    held = sum(_host(state, name).astype(np.float64) for name in mt._MASS_FIELDS[source])
    given = sum(fields[name].astype(np.float64) for name in mt._MASS_FIELDS[target])
    if target == 1:
        given = given + sum(_host(state, name).astype(np.float64)
                            for name in ICE if name in mt._MASS_FIELDS[source])
        if source == 3:
            pytest.skip("the phase of WSM3 is test_wsm3_and_wdm_family_nest_edges")
    np.testing.assert_allclose(given, held, rtol=4.0e-7)


@pytest.mark.gpu
@pytest.mark.parametrize("target", NEW)
def test_the_rime_factor_is_the_mean_of_the_merged_classes(target):
    state = _parent(18)
    fields = _all(_edge(18, target), state)
    qi, qs, qg, qh = (_host(state, name).astype(np.float64) for name in ICE)
    ice = qi + qs + qg + qh
    want = np.where(ice > 1.0e-12, (qi + qs + 400.0 / 22.5 * qg + 40.0 * qh)
                    / np.where(ice > 0, ice, 1.0), 1.0)
    if target == 15:
        np.testing.assert_allclose(fields["qrimef"], ice * want, rtol=1.0e-6)
    else:
        np.testing.assert_allclose(fields[mt._FERRIER_RIME[target]], want, rtol=1.0e-6)


@pytest.mark.gpu
@pytest.mark.parametrize("source", NEW)
def test_the_rimed_part_carries_the_whole_excess_of_the_factor(source):
    """Graupel at 400 and hail at 900 kg m-3 by the scheme's own relation."""
    state = _parent(source)
    fields = _all(_edge(source, 18), state)
    ice = _host(state, "qs" if source == 95 else "qi").astype(np.float64)
    factor = _host(state, mt._FERRIER_RIME[source]).astype(np.float64)
    if source == 15:
        factor = np.where(ice > 1.0e-12, factor / np.where(ice > 0, ice, 1.0), 1.0)
    excess = ice * (factor - 1.0)
    large = fields["qs"].astype(np.float64) + fields["qg"] + fields["qh"]
    given = (400.0 / 22.5 - 1.0) * fields["qg"].astype(np.float64) + 39.0 * fields["qh"]
    # As much as the large ice can carry at the density of hail.
    np.testing.assert_allclose(given, np.minimum(excess, 39.0 * large), rtol=2.0e-5, atol=1.0e-9)


@pytest.mark.gpu
@pytest.mark.parametrize("source", NEW)
@pytest.mark.parametrize("target", (4, 6, 8, 10, 18, 24, 50))
def test_ice_without_rime_gives_no_graupel_and_no_hail(source, target):
    state = _parent(source, rime=1.0)
    fields = _all(_edge(source, target), state)
    for name in ("qg", "qh", "qir"):
        if name in fields and target != 50:
            assert not fields[name].any(), name
    if target == 50:
        # P3's own edge counts snow as rime of fresh snow (100 kg m-3).
        rimed = fields["qir"] > 0
        np.testing.assert_allclose(fields["qir"][rimed] / fields["qib"][rimed], 100.0, rtol=1.0e-6)


@pytest.mark.gpu
@pytest.mark.parametrize("source,target", [(a, b) for a in NEW for b in NEW if a != b])
def test_the_three_hand_ice_and_rime_factor_over(source, target):
    state = _parent(source)
    fields = _all(_edge(source, target), state)
    held = {5: ("qi", "f_rimef"), 15: ("qi", "qrimef"), 95: ("qs", "f_rimef_phy")}
    ice, factor = (_host(state, name).astype(np.float64) for name in held[source])
    if source == 15:
        factor = np.where(ice > 1.0e-12, factor / np.where(ice > 0, ice, 1.0), 1.0)
    np.testing.assert_array_equal(fields[held[target][0]], ice.astype(np.float32))
    want = factor * ice if target == 15 else factor
    np.testing.assert_allclose(fields[held[target][1]], want, rtol=1.0e-6)


@pytest.mark.gpu
@pytest.mark.parametrize("target", NEW)
@pytest.mark.parametrize("source", [mp for mp in mt.PORTED_MP_PHYSICS
                                    if mp not in (3, 50, 52, *NEW)])
def test_a_start_from_an_analysis_has_the_words_of_the_edge(source, target):
    """gpuwm.ingest.start_classes on the processors, for the same masses."""
    from gpuwm.ingest import start_classes as sc

    state = _parent(source)
    classes = sc.start_classes_of(_run(source), _run(target, nested=True))
    held = {name.upper(): _host(state, name) for name in mt._MASS_FIELDS[source]}
    masses = {name: held[name] for name in ("QC", "QR")}
    masses[classes["ice"]] = held.get(classes["ice"], np.zeros(SHAPE, np.float32))
    masses.update(sc.join_classes({**held, **masses}, classes["joined"]))
    parts = {name: held[name] for names in classes["joined"].values() for name in names}
    theta = 300.0 + _host(state, "thp").astype(np.float64)
    given = sc.rime_of_start(
        classes, masses, parts,
        lambda: theta * (_host(state, "p").astype(np.float64) / 1.0e5) ** (287.0 / 1004.5), np)
    assert tuple(given) == sc.RIME_STATE[target]
    edge = _all(_edge(source, target), state)
    for name, value in given.items():
        assert value.dtype == np.float32
        np.testing.assert_array_equal(value, edge[name], err_msg=name)
    np.testing.assert_array_equal(masses[classes["ice"]], edge[classes["ice"].lower()])


@pytest.mark.gpu
def test_eta_ferriers_fractions_are_those_of_the_masses():
    """module_mp_etanew.F:233-256."""
    state = _parent(8)
    fields = _all(_edge(8, 95), state)
    qc, qr, qs = (fields[name].astype(np.float64) for name in ("qc", "qr", "qs"))
    np.testing.assert_allclose(fields["qt"], qc + qr + qs, rtol=2.0e-7)
    ice = qs > 1.0e-12
    np.testing.assert_allclose(fields["f_ice_phy"][ice], (qs / (qc + qr + qs))[ice], rtol=1.0e-6)
    rain = qr > 1.0e-12
    np.testing.assert_allclose(fields["f_rain_phy"][rain], (qr / (qc + qr))[rain], rtol=1.0e-6)
    assert not fields["f_rain_phy"][~rain].any()


@pytest.mark.gpu
@pytest.mark.parametrize("source,target", [
    (5, 8), (8, 5), (15, 18), (18, 15), (95, 10), (10, 95), (5, 50), (50, 15), (5, 95), (3, 5), (5, 3), (9, 5), (15, 13)])
def test_a_window_gives_the_words_of_the_whole(source, target):
    state = _parent(source)
    contract = _edge(source, target)
    cut = (slice(1, 5), slice(2, 6))
    window = mt.transition_source_window(state, cut)
    for name in mt.transition_target_fields(contract):
        if name == "rimi":
            continue            # a column diagnostic: windows hold whole columns too
        for coupled in (False, True):
            np.testing.assert_array_equal(
                _launch(contract, window, name, coupled=coupled),
                _launch(contract, state, name, coupled=coupled)[(slice(None),) + cut], err_msg=name)


@pytest.mark.gpu
@pytest.mark.parametrize("parent_mp,child_mp", [(95, 5), (5, 95), (5, 15), (95, 15), (5, 8), (95, 18)])
def test_the_way_back_keeps_the_rime_factor_the_edge_made(parent_mp, child_mp):
    """A nest's own array of the same name belongs to its scheme: whatever stands in it, the parent's is the same."""
    from gpuwm.core.nest import NestCoupler
    from test_nest_feedback_reverse_edge import _prepared
    from test_nest_feedback_reverse_edge_gpu import _device_pair
    cp = pytest.importorskip("cupy")

    held = {5: ("f_ice", "f_rain", "f_rimef"),
            95: ("f_ice_phy", "f_rain_phy", "f_rimef_phy")}
    results = []
    for other in (1.0, 7.0):
        parent, child = _device_pair(parent_mp, child_mp)
        for node, mp in ((parent, parent_mp), (child, child_mp)):
            for name in held.get(mp, ()):
                if getattr(node.state, name, None) is None:
                    setattr(node.state, name, cp.ones(node.state.p.shape, cp.float32))
        own = mt._FERRIER_RIME.get(child_mp)
        for name in held.get(child_mp, ()):
            getattr(child.state, name)[...] = 3.0 if name == own else other
        before = {name: getattr(parent.state, name).copy() for name in mt._STATE_FIELDS[parent_mp]}
        coupler = NestCoupler(child, feedback=1, smooth_option=0)
        coupler._bind_geometry = lambda: None
        coupler._feedback_surface = lambda plan: None
        _prepared(coupler, child)
        coupler.feedback_commit(child)
        after = {name: getattr(parent.state, name) for name in before}
        assert all(bool((after[name] != before[name]).any()) for name in before)
        results.append({name: cp.asnumpy(value) for name, value in after.items()})
    for name, value in results[0].items():
        np.testing.assert_array_equal(value.view("u4"), results[1][name].view("u4"), err_msg=name)
