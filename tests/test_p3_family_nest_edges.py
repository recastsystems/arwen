"""P3's four packages (mp=50, 51, 52, 53) at a mixed nest edge.

51 (predicted droplet number), 52 (two ice categories) and 53 (three-moment
ice) could not nest under or over another scheme, not even under P3 itself.
WRF has no rule to port for such an edge (it gives every domain the scheme of
the innermost one, module_check_a_mundo.F:774-790).  They take the edge of 50;
what they hold beyond it comes from P3's own rules: the specified droplet
number (module_mp_p3.F:2350), the sum of two categories that became alike
(:4680-4693) and the sixth moment of new ice (:254, :3682-3700).
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.config import P3_VARIANTS, RunConfig
from gpuwm.core import microphysics_transition as mt

NEW = (51, 52, 53)
FAMILY = (50, 51, 52, 53)
PARTNERS = (mt.PORTED_MP_PHYSICS[:mt.PORTED_MP_PHYSICS.index(53) + 1]
            if 53 in mt.PORTED_MP_PHYSICS else ())
EDGES = sorted({pair for new in NEW for other in PARTNERS if other != new
                for pair in ((new, other), (other, new))})
FROZEN = ("qi", "qi2", "qs", "qg", "qh")
SHAPE = (3, 6, 7)


def _run(mp, *, nested=False, **extra):
    return RunConfig(nx=16, ny=16, nz=4, dx=3000.0, dy=3000.0, ztop=10000.0,
                     dt=3.0, run_seconds=9.0, moist=True, moist_cq=True,
                     mp_physics=mp, nested=nested, **extra)


def _edge(source, target, **extra):
    return mt.resolve_microphysics_transition(
        _run(source), _run(target, nested=True, **extra))


def test_every_edge_of_the_three_resolves_both_ways():
    assert mt.PORTED_MP_PHYSICS[23:26] == NEW
    assert len(EDGES) == 2 * (3 * 23) + 3 * 2
    for source, target in EDGES:
        assert _edge(source, target).mixed
        back = mt.resolve_reverse_microphysics_transition(
            _run(source), _run(target, nested=True))
        assert (back.source_mp_physics, back.target_mp_physics) == (target, source)


def test_the_tables_are_those_of_the_scheme():
    from gpuwm.core.nest_fields import nest_field_kinds
    assert mt._P3_FAMILY == set(P3_VARIANTS)
    assert mt._P3_DROPLET_SCHEMES == {mp for mp, row in P3_VARIANTS.items() if row.predict_nc}
    dynamics = {"u", "v", "w", "t", "ph", "mu"}
    for mp in FAMILY:
        assert set(mt._TARGET_FIELDS[mp]) == set(nest_field_kinds(_run(mp))) - dynamics
    before = [name for mp in mt.PORTED_MP_PHYSICS[:23] for name in mt._TARGET_FIELDS[mp]]
    codes = {name: code for code, name in enumerate(dict.fromkeys(before))}
    assert {name: mt._EDGE_FIELD_CODES[name] for name in codes} == codes


def test_the_receipt_names_every_field_and_drops_no_water():
    for source, target in EDGES:
        rows = _edge(source, target).species_actions()
        dropped = {row["source_field"] for row in rows if row["action"] == "dropped"}
        assert not dropped & {"qv", "qc", "qr", *FROZEN} or target == 1, (source, target, dropped)
        assert set(mt._TARGET_FIELDS[target]) <= {row["target_field"] for row in rows}


def test_the_log_line_says_which_rule_an_edge_took():
    assert "200 per cm3" in mt.mixed_edge_entry_note(_edge(8, 51))
    assert "none in the second" in mt.mixed_edge_entry_note(_edge(8, 52))
    assert "mu = 10" in mt.mixed_edge_entry_note(_edge(8, 53))
    assert "ice categories are added" in mt.mixed_edge_entry_note(_edge(52, 8))
    assert mt.mixed_edge_entry_note(_edge(8, 50)) is None


# -- on the card ---------------------------------------------------------

def _parent(mp, *, theta_m=0):
    import cupy as cp

    rng = np.random.default_rng(20261230)
    planes = {"qv": rng.uniform(1.0e-3, 1.0e-2, SHAPE)}
    for name in ("qc", "qr", *FROZEN):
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
    for ice, rime, volume in (("qi", "qir", "qib"), ("qi2", "qir2", "qib2")):
        if rime in state:
            state[rime] = state[ice] * rng.uniform(0.0, 1.0, SHAPE)
            state[volume] = state[rime] / rng.uniform(100.0, 400.0, SHAPE)
    if mp == 5:
        state["f_rimef"] = rng.uniform(1.0, 40.0, SHAPE)
    if mp == 15:
        state["qrimef"] = rng.uniform(1.0, 40.0, SHAPE) * state["qi"]
    if mp == 95:
        state["f_rimef_phy"] = rng.uniform(1.0, 40.0, SHAPE)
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
@pytest.mark.parametrize("source,target", EDGES)
def test_an_edge_keeps_the_water_and_is_finite(source, target):
    """Kessler (mp=1) has no ice and drops it, as from every parent."""
    state = _parent(source)
    fields = _all(_edge(source, target), state)
    for name, value in fields.items():
        assert np.isfinite(value).all() and (value >= 0).all(), name
    held = sum(_host(state, name).astype(np.float64) for name in mt._MASS_FIELDS[source])
    given = sum(fields[name].astype(np.float64) for name in mt._MASS_FIELDS[target])
    if target == 1:
        given = given + sum(_host(state, name).astype(np.float64)
                            for name in FROZEN if name in mt._MASS_FIELDS[source])
    np.testing.assert_allclose(given, held, rtol=5.0e-7)


@pytest.mark.gpu
@pytest.mark.parametrize("partner", [mp for mp in PARTNERS if mp not in FAMILY])
@pytest.mark.parametrize("new", NEW)
def test_what_mp50_also_holds_is_mp50s_edge_word_for_word(new, partner):
    """Into the three from any scheme, and out of 51 and 53 into any scheme."""
    state = _parent(partner)
    for name in mt._TARGET_FIELDS[50]:
        np.testing.assert_array_equal(
            _launch(_edge(partner, new), state, name),
            _launch(_edge(partner, 50), state, name), err_msg=name)
    if new == 52:
        return
    state = _parent(new)
    for name in mt._TARGET_FIELDS[partner]:
        if name == "nc":
            continue
        np.testing.assert_array_equal(
            _launch(_edge(new, partner), state, name, coupled=True),
            _launch(_edge(50, partner), state, name, coupled=True), err_msg=name)


@pytest.mark.gpu
@pytest.mark.parametrize("target", (50, 51, 53, 8, 10, 18, 24, 3, 5, 16))
def test_two_categories_leave_as_their_sum(target):
    import cupy as cp
    state = _parent(52)
    one = SimpleNamespace(**{**vars(state), **{
        first: cp.asarray(getattr(state, first) + getattr(state, second))
        for second, first in mt._P3_SECOND_CATEGORY.items()}})
    for second in mt._P3_SECOND_CATEGORY:
        delattr(one, second)
    source = 51 if target != 51 else 50
    for name in mt._TARGET_FIELDS[target]:
        if name == "nc" and target == 51:
            continue
        np.testing.assert_array_equal(
            _launch(_edge(52, target), state, name),
            _launch(_edge(source, target), one, name), err_msg=name)


@pytest.mark.gpu
@pytest.mark.parametrize("source", [mp for mp in PARTNERS if mp != 52])
def test_a_two_category_nest_starts_with_an_empty_second(source):
    state = _parent(source)
    for name in mt._P3_SECOND_CATEGORY:
        assert not _launch(_edge(source, 52), state, name, coupled=True).any()


@pytest.mark.gpu
@pytest.mark.parametrize("target", NEW)
@pytest.mark.parametrize("source", [mp for mp in PARTNERS if mp not in NEW])
def test_the_droplet_number_is_the_parents_or_p3s_own(source, target):
    state = _parent(source)
    given = _launch(_edge(source, target), state, "nc").astype(np.float64)
    alt = _host(state, "alt").astype(np.float64)
    if source == 3:
        # Its cloud is water only at or above 0 C.
        wet = _launch(_edge(source, target), state, "qc") > 0
    else:
        wet = _host(state, "qc") > 0
    own = np.where(wet, 200.0e6 * alt, 0.0)
    held = {18: "qndrop"}.get(source, "nc")
    if hasattr(state, held):
        number = _host(state, held).astype(np.float64)
        if source in mt._WDM_FAMILY:
            number = number * alt                    # per cubic metre there
        own = np.where(number > 0, number, own)
    np.testing.assert_allclose(given, own, rtol=3.0e-7)


@pytest.mark.gpu
@pytest.mark.parametrize("target", (9, 14, 16, 26, 27, 28, 38, 900))
def test_a_parents_droplet_number_enters_the_schemes_that_predict_one(target):
    state = _parent(53)
    given = _launch(_edge(53, target), state, "nc").astype(np.float64)
    number = _host(state, "nc").astype(np.float64)
    alt = _host(state, "alt").astype(np.float64)
    own = np.where(number > 0, number, np.where(_host(state, "qc") > 0, 200.0e6 * alt, 0.0))
    if target in mt._WDM_FAMILY:
        own = own / alt
    np.testing.assert_allclose(given, own, rtol=4.0e-7)


@pytest.mark.gpu
@pytest.mark.parametrize("target", FAMILY)
@pytest.mark.parametrize("source", [mp for mp in PARTNERS
                                    if mp not in (*FAMILY, *mt._FERRIER_RIME, 3)])
def test_a_start_from_an_analysis_has_the_words_of_the_edge(source, target, monkeypatch):
    """gpuwm.ingest.start_classes on the processors, for the same masses."""
    from gpuwm.ingest import start_classes as sc

    monkeypatch.setattr(sc, "KEEPS_THE_EARLIER_START", ())
    state = _parent(source)
    # Grains below the smallest mass and rime the scheme does not count.
    for name, value in (("qi", 3.0e-15), ("qs", 4.0e-15), ("qg", 0.0), ("qh", 0.0)):
        if getattr(state, name, None) is not None:
            getattr(state, name)[0, 0, :3] = value
            getattr(state, name)[0, 1, :3] = 2.0 * value
    classes = sc.start_classes_of(_run(source), _run(target, nested=True))
    held = {name.upper(): _host(state, name) for name in mt._MASS_FIELDS[source]}
    ice = held.get("QI", np.zeros(SHAPE, np.float32))
    ice = sc.join_classes({**held, "QI": ice}, classes["joined"]).get("QI", ice)
    parts = {name: held[name] for names in classes["joined"].values() for name in names}
    given = sc.rime_of_start(classes, {"QI": ice}, parts, None, np)
    edge = _all(_edge(source, target), state)
    counts = ice >= np.float32(mt.P3_EDGE_QSMALL_KG_PER_KG)
    np.testing.assert_array_equal(np.where(counts, ice, np.float32(0.0)), edge["qi"])
    assert tuple(given) == ("qir", "qib") == sc.RIME_STATE[target]
    for name, value in given.items():
        assert value.dtype == np.float32
        np.testing.assert_array_equal(value, edge[name], err_msg=name)


def _shape_of(qzi, number, third):
    """mu from G(mu) = Z N / M3^2, with qzi^2 = N Z."""
    ratio = qzi ** 2 / third ** 2
    mu = np.linspace(0.0, 20.0, 20001)
    curve = ((6 + mu) * (5 + mu) * (4 + mu)) / ((3 + mu) * (2 + mu) * (1 + mu))
    return np.interp(-ratio, -curve, mu)


@pytest.mark.gpu
@pytest.mark.parametrize("source", (8, 18, 10, 3, 5))
def test_the_sixth_moment_gives_the_shape_of_new_ice(source):
    """Third moment of the merged ice at the densities its number is sized by."""
    state = _parent(source)
    qzi = _launch(_edge(source, 53), state, "qzi").astype(np.float64)
    # NSSL holds graupel and hail apart, so its edge tells the four masses.
    parts = {name: _launch(_edge(source, 18), state, name).astype(np.float64)
             for name in ("qi", "qs", "qg", "qh")} if source != 18 else {
             name: _host(state, name).astype(np.float64) for name in ("qi", "qs", "qg", "qh")}
    if source == 10:
        parts["qh"], parts["qg"] = _host(state, "qg").astype(np.float64), 0.0
    third = 6.0 / np.pi * (parts["qi"] / 900.0 + parts["qs"] / 100.0
                           + parts["qg"] / 400.0 + parts["qh"] / 900.0)
    ice = third > 1.0e-12
    assert ice.any()
    np.testing.assert_allclose(_shape_of(qzi[ice], None, third[ice]), 10.0, atol=2.0e-2)
    assert not qzi[~ice].any()


@pytest.mark.gpu
@pytest.mark.parametrize("source", (50, 51, 52))
def test_the_sixth_moment_of_p3s_own_ice(source):
    state = _parent(source)
    contract = _edge(source, 53)
    qzi = _launch(contract, state, "qzi").astype(np.float64)
    qi, ni, qir, qib = (_launch(contract, state, name).astype(np.float64)
                        for name in ("qi", "ni", "qir", "qib"))
    ice = (qi > 1.0e-14) & (ni > 0)
    mean = qi[ice] / ni[ice]
    size = (mean / 0.0121) ** (1.0 / 1.9)
    bulk = np.minimum(900.0, 6.0 / np.pi * mean / size ** 3)
    third = 6.0 / np.pi * (np.maximum(qi - qir, 0.0)[ice] / bulk + qib[ice])
    np.testing.assert_allclose(_shape_of(qzi[ice], None, third), 10.0, atol=3.0e-2)


@pytest.mark.gpu
@pytest.mark.parametrize("source,target", [(a, b) for a in FAMILY for b in FAMILY if a != b])
def test_the_family_carries_word_for_word(source, target):
    state = _parent(source)
    both = set(mt._TARGET_FIELDS[source]) & set(mt._TARGET_FIELDS[target])
    for name in both - ({"nc"} if source != 50 else set()):
        want = _host(state, name)
        for second, first in mt._P3_SECOND_CATEGORY.items():
            if source == 52 and name == first:
                want = want + _host(state, second)
        np.testing.assert_array_equal(_launch(_edge(source, target), state, name), want, err_msg=name)
    exact = _edge(source, target, hydrometeor_handover_numbers=False)
    np.testing.assert_array_equal(
        _launch(exact, state, "ni"), _launch(_edge(source, target), state, "ni"))


@pytest.mark.gpu
@pytest.mark.parametrize("source,target", [
    (52, 8), (8, 52), (53, 18), (18, 53), (50, 53), (52, 53), (53, 52), (51, 50), (16, 51), (52, 16),
    (52, 5), (5, 53), (3, 52), (52, 3), (52, 13)])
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
