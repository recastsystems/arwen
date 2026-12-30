"""A nest born mid-run gets its land state the way WRF gives one.

THE PROBLEM.  A spawn-at-trigger nest is materialized from the LIVE
parent (that is the point: it is born inside the storm its trigger saw)
on its OWN-GRID statics.  Neither ingredient carries soil.  The parent's
soil is on the parent's grid; the own-grid statics are climatological
ground, not state.  Until this landed, the real-data spawn route refused
rather than integrate a nest on undefined land.

THE PRACTICE, and it is not ArWen's invention.  WRF has exactly two
routes for a nest that starts later than its parent (Users' Guide chapter
5, "Nesting"):

* ``fine_input_stream = 2`` -- 3-D meteorology interpolated from the
  parent, static AND MASKED SURFACE fields (soil temperature and moisture
  among them) read from the nest's own ``wrfinput``.  That file is a
  ``real.exe`` product at the nest's footprint and start time, so the
  route presupposes knowing both in advance.
* ``input_from_file = .false.`` -- "the model interpolates all variables
  required in the nest from the coarse domain fields".

A trigger-spawned nest picks its footprint mid-run, from a storm the
analysis does not contain, so the first route cannot exist for it.  The
second is therefore the route -- and it is the same operator WRF runs
unconditionally at EVERY nest birth (``med_nest_initial`` calls
``med_interp_domain(parent, nest)`` before any input file is consulted,
share/mediation_integrate.F:670) and, via the identical call after each
``shift_domain_em``, at every moving-nest leading edge
(share/mediation_nest_move.F:186).  The surface/soil family does not go
through a plain interpolator on that path: the Registry names a
landmask-aware one per field
(``i02rhd=(interp_mask_field:lu_index,iswater)``, Registry.EM_COMMON:790
and :839-841/:868-872/:1417; ``,isice`` for XICE at :842).

These tests pin the operator against the Fortran and the spawn-time
assembly against the receipt discipline ``donor_fill_plan`` set: every
land/water conflict COUNTED, never silent.  Everything here is host
NumPy -- the operator is a one-shot at birth, and a CPU test is the
accurate instrument for it.
"""

from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import requires_gpu

from gpuwm.core.nest_interp import (MASK_INTERP_BRANCHES, _donor_maps,
                                    interp_mask_field, mask_donor_index)
from gpuwm.ingest.nest_spawn_init import (SEA_ICE_MASKED_FIELDS,
                                          SpawnInitRefusal,
                                          spawn_land_state_from_parent)
from gpuwm.ingest.relocation_init import LAND_SURFACE_CONTINUATION_FIELDS
from gpuwm.core.physics import DECLARED_CONSTANT_GLW_WM2  # noqa: E402

#: The idealised constant downward longwave these fixtures declare.
#:
#: ``gpuwm.core.physics.initialize_physics`` no longer defaults ``glw``
#: (300.0 through 1.8.7): a land-surface suite with no longwave scheme
#: must state where its downward longwave comes from instead of being
#: handed a plausible-looking 300 W m-2 nobody chose.  These are
#: idealised columns; the constant is the right answer for them and this
#: is where they say so.  The VALUE is 1.8.7's default, so every fixture
#: below integrates exactly the numbers it always did.
_IDEALISED_GLW = DECLARED_CONSTANT_GLW_WM2

ISWATER = 17          # the MODIS water category, the usual iswater
ISICE = 15
LAND_CAT = 5.0
_PNY = _PNX = 14
_CNY = _CNX = 9
_RATIO = 3


def _parent_landuse(*, coast_col=None, water=False, ice=False):
    """All land, all water, or land east of ``coast_col``."""
    if coast_col is None:
        value = ISICE if ice else ISWATER if water else LAND_CAT
        return np.full((_PNY, _PNX), float(value))
    return (np.where(np.arange(_PNX)[None, :] < coast_col, ISWATER, LAND_CAT)
            * np.ones((_PNY, 1)))


def _child_landuse(value=LAND_CAT):
    return np.full((_CNY, _CNX), float(value))


# ---------------------------------------------------------------------------
# The operator: interp_fcn.F:4075-4275, transcribed by hand
# ---------------------------------------------------------------------------

def test_mask_donor_index_is_the_fortran_pickup_arithmetic():
    """interp_fcn.F:4140-4155, both parities.

    Odd ratios land the middle child cell exactly on the parent centre
    (offset 0); even ratios never do.  This is NOT the SINT donor map --
    that one takes the CONTAINING cell, and the difference is why both
    are transliterated rather than shared.
    """
    donor, frac = mask_donor_index(9, 3, 3)
    assert donor.tolist() == [1, 2, 2, 2, 3, 3, 3, 4, 4]
    assert np.allclose(frac, [2 / 3, 0, 1 / 3, 2 / 3, 0, 1 / 3,
                              2 / 3, 0, 1 / 3])
    donor2, frac2 = mask_donor_index(6, 2, 3)
    assert donor2.tolist() == [1, 2, 2, 3, 3, 4]
    assert np.allclose(frac2, [0.75, 0.25, 0.75, 0.25, 0.75, 0.25])
    sint_ci, _ip = _donor_maps(9, 3, 3, 0, _PNX, "x")
    assert sint_ci.tolist() == [2, 2, 2, 3, 3, 3, 4, 4, 4]
    assert sint_ci.tolist() != donor.tolist()


def test_mask_field_is_bitwise_bilinear_where_the_classes_agree():
    """Branch 1 (:4224-4232), evaluated in the field's own FP32 as WRF's
    REAL arithmetic does -- bitwise, not merely close."""
    rng = np.random.default_rng(11)
    parent = rng.uniform(280.0, 300.0, (_PNY, _PNX)).astype(np.float32)
    out, counts = interp_mask_field(
        parent, nri=_RATIO, nrj=_RATIO, i_parent_start=3, j_parent_start=3,
        child_landuse=_child_landuse(), parent_landuse=_parent_landuse(),
        flag_category=ISWATER)
    assert counts["same_class_bilinear"] == _CNY * _CNX
    assert counts["class_matched_average"] == 0
    assert counts["opposite_class_bilinear"] == 0
    assert out.dtype == np.float32

    ci, dx = mask_donor_index(_CNX, _RATIO, 3)
    cj, dy = mask_donor_index(_CNY, _RATIO, 3)
    one = np.float32(1.0)
    for j, i in ((0, 0), (4, 7), (8, 8), (3, 1)):
        a, b = np.float32(dx[i]), np.float32(dy[j])
        cix, cjy = ci[i], cj[j]
        manual = ((one - a) * ((one - b) * parent[cjy, cix]
                               + b * parent[cjy + 1, cix])
                  + a * ((one - b) * parent[cjy, cix + 1]
                         + b * parent[cjy + 1, cix + 1]))
        assert manual.view(np.uint32) == out[j, i].view(np.uint32)


def test_spawn_soil_window_keeps_full_nest_donors():
    rng = np.random.default_rng(14)
    parent = rng.uniform(280.0, 300.0, (4, _PNY, _PNX)).astype(np.float32)
    landuse = _parent_landuse(coast_col=7)
    child_landuse = _child_landuse()
    child_landuse[:, :2] = ISWATER
    common = dict(nri=_RATIO, nrj=_RATIO, i_parent_start=6, j_parent_start=4,
                  child_landuse=child_landuse, parent_landuse=landuse,
                  flag_category=ISWATER)
    whole, _ = interp_mask_field(parent, **common)
    window = (slice(1, 8), slice(3, 9))
    cropped, _ = interp_mask_field(parent, window=window, **common)
    np.testing.assert_array_equal(cropped, whole[(...,) + window])


def test_mask_field_never_pulls_land_state_across_a_coast():
    """Branch 2 (:4266-4290), and the whole reason the mask exists.

    A child that is all land over a parent coast must take LAND values
    wherever a land corner exists.  A plain bilinear blends the sea in and
    hands Noah a soil column 25 K wrong; the negative control shows it
    doing exactly that over the same geometry.
    """
    plu = _parent_landuse(coast_col=7)
    parent = np.where(plu == ISWATER, 275.0, 300.0).astype(np.float32)
    common = dict(nri=_RATIO, nrj=_RATIO, i_parent_start=6, j_parent_start=4,
                  child_landuse=_child_landuse(), flag_category=ISWATER)
    out, counts = interp_mask_field(parent, parent_landuse=plu, **common)
    assert counts["class_matched_average"] > 0, (
        "the fixture must straddle the parent coast or it proves nothing")
    assert counts["same_class_bilinear"] > 0
    assert set(np.unique(out).tolist()) == {275.0, 300.0}

    plain, plain_counts = interp_mask_field(
        parent, parent_landuse=np.full_like(plu, LAND_CAT), **common)
    assert plain_counts["class_matched_average"] == 0
    blended = (plain > 275.0) & (plain < 300.0)
    assert blended.any(), "negative control never blended; fixture is inert"


def test_mask_field_counts_the_class_conflict_instead_of_hiding_it():
    """The island/lake case, where WRF's own comment (:4232) says it has
    "no better way".  ArWen does the same thing and COUNTS it."""
    parent = np.full((_PNY, _PNX), 300.0, dtype=np.float32)
    out, counts = interp_mask_field(
        parent, nri=_RATIO, nrj=_RATIO, i_parent_start=3, j_parent_start=3,
        child_landuse=_child_landuse(ISWATER),
        parent_landuse=_parent_landuse(), flag_category=ISWATER)
    cells = _CNY * _CNX
    assert counts["opposite_class_bilinear"] == cells
    assert counts["same_class_bilinear"] == 0
    assert counts["child_flag_class_cells"] == cells
    assert np.allclose(out, 300.0)
    assert sum(counts[name] for name in MASK_INTERP_BRANCHES) == counts["cells"]


def test_mask_field_decides_once_per_column_for_a_soil_stack():
    """WRF's nk loop re-decides nothing: the mask is 2-D, the field is not."""
    plu = _parent_landuse(coast_col=7)
    layer = np.where(plu == ISWATER, 275.0, 300.0).astype(np.float32)
    stack = np.stack([layer + 2.0 * k for k in range(4)]).astype(np.float32)
    common = dict(nri=_RATIO, nrj=_RATIO, i_parent_start=6, j_parent_start=4,
                  child_landuse=_child_landuse(), parent_landuse=plu,
                  flag_category=ISWATER)
    flat, flat_counts = interp_mask_field(layer, **common)
    out, counts = interp_mask_field(stack, **common)
    assert out.shape == (4, _CNY, _CNX)
    assert counts == flat_counts
    for k in range(4):
        assert np.array_equal(out[k], flat + np.float32(2.0 * k))


def test_mask_field_masks_sea_ice_on_its_own_flag_category():
    """XICE carries ``interp_mask_field:lu_index,isice`` (Registry:842),
    not iswater.  Same operator, same geometry, different flag, and it
    must reach a different answer -- three parent classes are needed to
    see it, because a two-class fixture makes the two flags degenerate.
    """
    column = np.arange(_PNX)[None, :]
    plu = (np.where(column < 6, ISICE,
                    np.where(column < 9, ISWATER, LAND_CAT))
           * np.ones((_PNY, 1)))
    parent = np.where(plu == ISICE, 1.0,
                      np.where(plu == ISWATER, 0.5, 0.0)).astype(np.float32)
    common = dict(nri=_RATIO, nrj=_RATIO, i_parent_start=9, j_parent_start=4,
                  child_landuse=_child_landuse(ISICE), parent_landuse=plu)
    on_ice, ice_counts = interp_mask_field(
        parent, flag_category=ISICE, **common)
    on_water, water_counts = interp_mask_field(
        parent, flag_category=ISWATER, **common)
    assert ice_counts != water_counts
    assert not np.array_equal(on_ice, on_water)
    # Keyed on ISICE the child's class is absent from every coarse cell,
    # so WRF's uniform branch blends water and land.  Keyed on ISWATER the
    # child is simply not-water, so the mixed cells take the land corners
    # alone and never blend the sea in.
    assert ice_counts["opposite_class_bilinear"] == _CNY * _CNX
    assert water_counts["class_matched_average"] > 0
    assert ((on_ice > 0.0) & (on_ice < 0.5)).any()
    assert set(np.unique(on_water).tolist()) == {0.0, 0.5}


def test_mask_field_refuses_an_off_grid_placement():
    with pytest.raises(ValueError, match="outside the parent extent"):
        interp_mask_field(
            np.zeros((_PNY, _PNX), np.float32), nri=_RATIO, nrj=_RATIO,
            i_parent_start=12, j_parent_start=3,
            child_landuse=_child_landuse(),
            parent_landuse=_parent_landuse(), flag_category=ISWATER)


def test_mask_field_refuses_a_mask_that_does_not_match_its_field():
    with pytest.raises(ValueError, match="parent land-use mask"):
        interp_mask_field(
            np.zeros((10, 10), np.float32), nri=_RATIO, nrj=_RATIO,
            i_parent_start=3, j_parent_start=3,
            child_landuse=_child_landuse(),
            parent_landuse=_parent_landuse(), flag_category=ISWATER)


# ---------------------------------------------------------------------------
# The spawn-time assembly
# ---------------------------------------------------------------------------

def _driver_fields(*, layers=4, omit=()):
    """A parent driver's land inventory, each field distinctly valued."""
    rng = np.random.default_rng(5)
    fields = {}
    for index, name in enumerate(LAND_SURFACE_CONTINUATION_FIELDS):
        if name in omit:
            continue
        shape = ((layers, _PNY, _PNX)
                 if name in ("tslb", "smois", "sh2o", "smcrel")
                 else (_PNY, _PNX))
        fields[name] = (rng.uniform(0.0, 1.0, shape).astype(np.float32)
                        + np.float32(index))
    return fields


def _parent_node(fields, *, grid_id=1):
    return SimpleNamespace(
        cfg=SimpleNamespace(grid_id=grid_id),
        state=SimpleNamespace(physics=SimpleNamespace(fields=fields)))


def _child_dc(*, i=6, j=4, grid_id=2):
    return SimpleNamespace(run=SimpleNamespace(sf_surface_physics=2, sf_lake_physics=0),
                           grid_id=grid_id, parent_grid_ratio=_RATIO,
                           i_parent_start=i, j_parent_start=j)


_ATTRS = {"MMINLU": "MODIFIED_IGBP_MODIS_NOAH",
          "ISWATER": ISWATER, "ISICE": ISICE, "ISLAKE": 21}


def _spawn_land(*, child_lu=None, parent_lu=None, fields=None, **kwargs):
    return spawn_land_state_from_parent(
        _child_dc(**kwargs), _parent_node(fields or _driver_fields()),
        static_fields={"LU_INDEX": (_child_landuse() if child_lu is None
                                    else child_lu)},
        parent_static_fields={"LU_INDEX": (_parent_landuse(coast_col=7)
                                           if parent_lu is None
                                           else parent_lu)},
        landuse_attrs=_ATTRS)


def test_spawn_land_state_covers_the_whole_continuation_inventory():
    """Every field a relocation carries, a birth interpolates.  The two
    events differ in WHERE the state comes from, never in WHICH state."""
    product = _spawn_land()
    fields, receipt = product["fields"], product["receipt"]
    assert set(fields) == set(LAND_SURFACE_CONTINUATION_FIELDS)
    assert receipt["fields_absent"] == []
    assert receipt["fields_shape_skipped"] == {}
    for name, value in fields.items():
        expected = ((4, _CNY, _CNX)
                    if name in ("tslb", "smois", "sh2o", "smcrel")
                    else (_CNY, _CNX))
        assert value.shape == expected, name
        assert np.isfinite(value).all(), name
    assert receipt["operator"].startswith("interp_mask_field")
    assert receipt["parent_grid_ratio"] == _RATIO
    assert receipt["placement"] == [6, 4]
    assert receipt["accumulators_reinitialized"] is True


def test_the_sea_ice_family_is_keyed_on_isice_and_the_rest_on_iswater():
    """The Registry spells the flag per field; the receipt shows both
    families keyed separately rather than one blanket mask."""
    receipt = _spawn_land()["receipt"]
    by_flag = receipt["by_mask_flag"]
    assert set(by_flag) == {"iswater", "isice"}
    assert by_flag["isice"]["flag_category"] == ISICE
    assert by_flag["iswater"]["flag_category"] == ISWATER
    assert set(by_flag["isice"]["fields"]) == (
        SEA_ICE_MASKED_FIELDS & set(LAND_SURFACE_CONTINUATION_FIELDS))
    assert "tslb" in by_flag["iswater"]["fields"]
    assert "xice" not in by_flag["iswater"]["fields"]


def test_the_newborns_ice_is_as_thick_as_the_parents_ice_not_its_open_water():
    """The parent's open water holds the start's 1 m, which is no ice: the
    newborn's edge of a 0.3 m pack was born up to 1 m thick."""
    water = _parent_landuse(water=True)
    ice = np.zeros((_PNY, _PNX), np.float32)
    ice[:, :7] = 0.8
    fields = {**_driver_fields(), "xice": ice,
              "ice_thickness": np.where(ice > 0, 0.3, 1.0).astype(np.float32)}
    born = _spawn_land(parent_lu=water, child_lu=_child_landuse(ISWATER),
                       fields=fields)["fields"]
    has = born["xice"] > 0
    assert has.any() and not has.all()
    np.testing.assert_allclose(born["ice_thickness"][has], 0.3, rtol=1e-6)
    # 0 is "no ice here": the driver starts such a column at its own prior.
    assert (born["ice_thickness"][~has] == 0).all()


def test_the_land_class_conflicts_are_counted_not_swallowed():
    """A child whose finer statics resolve land where the parent said sea
    has cells with no same-class donor.  They are reported, with a number.
    """
    all_sea = _parent_landuse(water=True)
    fields = {**_driver_fields(), "xice": np.zeros((_PNY, _PNX), np.float32)}
    conflicted = _spawn_land(parent_lu=all_sea, fields=fields)["receipt"]
    assert conflicted["land_class_conflict_cells"] > 0
    assert (conflicted["by_mask_flag"]["iswater"]["counts"]
            ["opposite_class_bilinear"] == _CNY * _CNX)
    # Control: same child over a parent that agrees with it has none.
    agreed = _spawn_land(parent_lu=_parent_landuse(), fields=fields)["receipt"]
    assert agreed["land_class_conflict_cells"] == 0
    assert (agreed["by_mask_flag"]["iswater"]["counts"]
            ["same_class_bilinear"] == _CNY * _CNX)


def test_a_field_the_parent_never_allocated_is_named_not_invented():
    """The transplant's rule, kept: skipped by name, listed in the receipt."""
    product = _spawn_land(fields=_driver_fields(omit=("smcrel", "snotime")))
    assert product["receipt"]["fields_absent"] == ["smcrel", "snotime"]
    assert "smcrel" not in product["fields"]
    assert "tslb" in product["fields"]


def test_a_six_layer_soil_column_rides_through_whole():
    """RUC's nine layers and Noah's four are the same operator: the layer
    axis is not the mask's business."""
    product = _spawn_land(fields=_driver_fields(layers=9))
    assert product["fields"]["tslb"].shape == (9, _CNY, _CNX)
    assert product["fields"]["tsk"].shape == (_CNY, _CNX)


def test_a_field_off_the_parent_mass_grid_is_skipped_by_name():
    fields = _driver_fields()
    fields["ust"] = np.zeros((_PNY, _PNX + 1), dtype=np.float32)
    product = _spawn_land(fields=fields)
    assert product["receipt"]["fields_shape_skipped"] == {
        "ust": [_PNY, _PNX + 1]}
    assert "ust" not in product["fields"]


def test_spawn_land_state_refuses_a_parent_with_no_driver():
    with pytest.raises(SpawnInitRefusal, match="no physics driver"):
        spawn_land_state_from_parent(
            _child_dc(),
            SimpleNamespace(cfg=SimpleNamespace(grid_id=1),
                            state=SimpleNamespace(physics=None)),
            static_fields={"LU_INDEX": _child_landuse()},
            parent_static_fields={"LU_INDEX": _parent_landuse()},
            landuse_attrs=_ATTRS)


@pytest.mark.parametrize("missing", ["child", "parent"])
def test_spawn_land_state_refuses_without_land_use_categories(missing):
    """WRF's masked interpolator keys on LU_INDEX; without one there is no
    defined behaviour, so this refuses instead of falling back to plain."""
    statics = {"LU_INDEX": _child_landuse()}
    parent_statics = {"LU_INDEX": _parent_landuse()}
    if missing == "child":
        statics = {"HGT_M": np.zeros((_CNY, _CNX))}
    else:
        parent_statics = {"HGT_M": np.zeros((_PNY, _PNX))}
    with pytest.raises(SpawnInitRefusal, match="no LU_INDEX"):
        spawn_land_state_from_parent(
            _child_dc(), _parent_node(_driver_fields()),
            static_fields=statics, parent_static_fields=parent_statics,
            landuse_attrs=_ATTRS)


def test_the_interpolated_state_is_the_parents_where_they_agree():
    """The calibration point: a uniform-class parent field comes across
    unchanged in value, so nothing about the mask perturbs a clean case."""
    fields = _driver_fields()
    fields["tslb"] = np.full((4, _PNY, _PNX), 287.5, dtype=np.float32)
    fields["tsk"] = np.full((_PNY, _PNX), 291.25, dtype=np.float32)
    product = _spawn_land(parent_lu=_parent_landuse(), fields=fields)
    assert np.all(product["fields"]["tslb"] == np.float32(287.5))
    assert np.all(product["fields"]["tsk"] == np.float32(291.25))


@pytest.mark.parametrize("exact", (False, True))
def test_a_newborns_land_takes_land_and_its_lakes_take_water(monkeypatch, exact):
    """Breakage: the mask knew ISWATER alone, so land beside a lake was born with the lake's soil moisture (1.0) and
    temperature, and a lake with the skin temperature of the land around it.  Against a plain loop over random maps."""
    from gpuwm import wrf_exact
    monkeypatch.setattr(wrf_exact, "ENABLED", exact)
    rng, sea, lake, seen = np.random.default_rng(6), ISWATER, _ATTRS["ISLAKE"], set()
    kinds, window = [int(LAND_CAT), int(LAND_CAT), sea, lake, lake], (slice(2, 7), slice(1, 6))
    (cj, dy), (ci, dx) = mask_donor_index(_CNY, _RATIO, 4), mask_donor_index(_CNX, _RATIO, 6)
    for _ in range(6):
        parent, child = rng.choice(kinds, (_PNY, _PNX)), rng.choice(kinds, (_CNY, _CNX))
        fields = _driver_fields()
        ice = np.where((parent != LAND_CAT) & (rng.random(parent.shape) < 0.4), np.float32(0.8), np.float32(0))
        fields["xice"] = ice
        statics = dict(static_fields={"LU_INDEX": child, "LANDMASK": child == LAND_CAT},
                       parent_static_fields={"LU_INDEX": parent}, landuse_attrs=_ATTRS)
        born, part = (spawn_land_state_from_parent(_child_dc(), _parent_node(fields), window=part, **statics)["fields"]
                      for part in (None, window))
        for name, value in born.items():
            np.testing.assert_array_equal(part[name], value[(..., *window)], err_msg=name)
        for j, i in np.ndindex(child.shape):
            around = [(cj[j] + b, ci[i] + a) for b in (0, 1) for a in (0, 1)]
            weight = [(dy[j] if b else 1 - dy[j]) * (dx[i] if a else 1 - dx[i]) for b in (0, 1) for a in (0, 1)]
            at_sea = [at for at in around if parent[at] == sea]
            not_sea = [at for at in around if parent[at] != sea]
            water = [at for at in around if parent[at] != LAND_CAT and not (exact and ice[at] > 0)]
            land = [at for at in not_sea if parent[at] == LAND_CAT or exact and ice[at] > 0]
            for name in ("tsk", "tslb", "smois", "snow", "xice", "psfc"):
                own = {int(LAND_CAT): land, sea: at_sea, lake: water or not_sea}[child[j, i]]
                if name == "xice":
                    own = {int(LAND_CAT): [at for at in around if ice[at] == 0], sea: around, lake: water}[child[j, i]]
                if name == "psfc":              # a pressure does not know what lies under it
                    own = at_sea if child[j, i] == sea else not_sea
                value = [fields[name][(..., *at)].astype(float) for at in around]
                want = (sum(w * v for w, v in zip(weight, value)) if len(own) in (0, 4) else
                        sum(v for v, at in zip(value, around) if at in own) / len(own))
                if name == "xice" and child[j, i] == LAND_CAT and not exact:
                    want = 0.0
                np.testing.assert_allclose(born[name][..., j, i], want, rtol=2e-6, atol=1e-6, err_msg=f"{name} {j} {i}")
            seen.add((int(child[j, i]), min(len(water), 1), min(len(land), 1)))
    assert {(int(LAND_CAT), 1, 1), (int(LAND_CAT), 1, 0), (lake, 1, 1), (lake, 0, 1), (sea, 1, 1)} <= seen


# ---------------------------------------------------------------------------
# The birth certificate: the land accounting must reach the receipt
# ---------------------------------------------------------------------------

def test_the_spawn_receipt_carries_the_preparers_land_accounting():
    """The preparer owns the land half of the birth, so its receipt has to
    travel -- through the same duck-typed ``last_receipt`` seam the
    relocation runner reads.  A route with no preparer carries None rather
    than failing, which is what keeps the idealized path unaffected.
    """
    from test_nest_spawn_init import _experiment, _live_parent

    from gpuwm.ingest.nest_spawn_init import spawn_child_from_parent

    exp = _experiment()
    parent, _grids = _live_parent(exp)
    child_dc = exp.domains[1]

    class _Preparer:
        last_receipt = {"land_surface": {"land_class_conflict_cells": 7},
                        "driver_rebuild_seconds": 0.5}

        def __call__(self, initialized, dc, parent_node):
            assert initialized.state is not None

    receipt = spawn_child_from_parent(
        child_dc, parent, array_module=np, on_child_built=_Preparer())
    assert receipt["land_surface"] == _Preparer.last_receipt
    assert receipt["land_surface"]["land_surface"][
        "land_class_conflict_cells"] == 7

    bare = spawn_child_from_parent(
        child_dc, parent, array_module=np, on_child_built=lambda *a: None)
    assert bare["land_surface"] is None


@requires_gpu
def test_the_newborns_driver_comes_up_on_the_card_carrying_parent_soil():
    """The seam that was refusing, run on the artifact.

    Not a mock: a real ``initialize_physics`` allocation on the device,
    fed the parent-interpolated soil a spawn produces, on a child grid
    that straddles the parent's coast.  The device arrays must carry the
    masked answer bitwise -- and must DIFFER from the plain-bilinear one,
    or the mask rode along without doing anything (the exact-0.0-delta
    trap).
    """
    import cupy as cp

    from gpuwm.config import validate_run_config
    from gpuwm.core.physics import initialize_physics
    from test_physics import _balanced_state, _mp_only_cfg, _tables_or_skip

    _tables_or_skip()
    plu = _parent_landuse(coast_col=7)
    fields = _driver_fields()
    # A coast the parent resolves and the child does not agree with: cold
    # sea, warm land, and a child that is land the whole way across.
    fields["tslb"] = np.stack([
        np.where(plu == ISWATER, 274.0 + k, 299.0 + k) for k in range(4)
    ]).astype(np.float32)
    fields["tsk"] = np.where(plu == ISWATER, 274.0, 299.0).astype(np.float32)
    fields["xice"] = np.zeros_like(fields["xice"])
    product = _spawn_land(parent_lu=plu, fields=fields)
    masked = product["fields"]
    assert product["receipt"]["by_mask_flag"]["iswater"]["counts"][
        "class_matched_average"] > 0

    cfg = validate_run_config(_mp_only_cfg(
        nx=_CNX, ny=_CNY, sf_sfclay_physics=1, sf_surface_physics=2,
        num_soil_layers=4))
    state = _balanced_state(cp, cfg)
    assert tuple(state.mup.shape) == (_CNY, _CNX)
    driver = initialize_physics(
        state, cfg, tsk=masked["tsk"],
        soil_temperature=masked["tslb"], soil_moisture=masked["smois"],
        liquid_moisture=masked["sh2o"], glw=_IDEALISED_GLW)
    on_card = cp.asnumpy(driver.fields["tslb"])
    assert on_card.shape == (4, _CNY, _CNX)
    assert np.array_equal(on_card, masked["tslb"].astype(np.float32))
    assert np.array_equal(cp.asnumpy(driver.fields["tsk"]),
                          masked["tsk"].astype(np.float32))
    # The masked column never took a sea value where a land donor existed.
    assert on_card[0].min() == np.float32(274.0)      # the island cells
    assert on_card[0].max() == np.float32(299.0)

    # A/B: the same geometry with the mask disabled must land DIFFERENT
    # bytes on the card, or this test proves nothing about the mask.
    from gpuwm.core.nest_interp import interp_mask_field

    plain, _counts = interp_mask_field(
        fields["tslb"], nri=_RATIO, nrj=_RATIO,
        i_parent_start=6, j_parent_start=4,
        child_landuse=_child_landuse(),
        parent_landuse=np.full_like(plu, LAND_CAT), flag_category=ISWATER)
    control = initialize_physics(
        state, cfg, tsk=masked["tsk"], soil_temperature=plain,
        soil_moisture=masked["smois"], liquid_moisture=masked["sh2o"],
        glw=_IDEALISED_GLW)
    delta = np.abs(cp.asnumpy(control.fields["tslb"]) - on_card)
    assert delta.max() > 1.0, (
        "masked and plain interpolation agreed exactly; the treatment "
        "never ran")


def test_the_spawn_preparer_refuses_before_it_can_invent_land_state():
    """Both inputs the masked interpolator needs are named, not defaulted:
    the newborn's own-grid categories and the parent's."""
    from gpuwm import runtime

    initialized = SimpleNamespace(static_fields=None, grid=None, state=None)
    model = SimpleNamespace(_prepared_by_grid_id={}, _activation_context={})
    preparer = runtime.RealSpawnChildPreparer(
        exp=SimpleNamespace(), data=SimpleNamespace(), model=model)
    parent = SimpleNamespace(cfg=SimpleNamespace(grid_id=1))
    with pytest.raises(SpawnInitRefusal, match="no static fields"):
        preparer(initialized, _child_dc(), parent)

    initialized = SimpleNamespace(
        static_fields={"LU_INDEX": _child_landuse()}, grid=None, state=None)
    with pytest.raises(SpawnInitRefusal, match="no statics on record"):
        preparer(initialized, _child_dc(), parent)


@pytest.mark.parametrize("exact", (False, True))
def test_a_nest_born_under_a_storm_starts_warm_beneath_a_trace_of_hail(monkeypatch, exact):
    """NOAHMP_INIT puts canopy and ground at 273.15 K wherever SNOW > 0.  A downscaled child was mended; a nest born or
    moved during the run went through the same start and started at freezing under a few tenths of a millimetre of hail."""
    from datetime import datetime

    import gpuwm.core.cam_ozone as cam_ozone
    import gpuwm.core.landuse as landuse
    import gpuwm.core.physics as physics
    import gpuwm.ingest.vegetation as vegetation
    import gpuwm.runtime as runtime
    import gpuwm.wrf_exact as wrf_exact

    class Built(Exception):
        pass

    def stop(*_args, **_kwargs):
        raise Built

    snow = np.array([[0.0, 0.3, 40.0]], np.float32)
    started = np.where(snow > 0, np.float32(273.15), np.float32(298.0))
    skins = ("tvxy", "tgxy", "tahxy", "t2mvxy", "t2mbxy")
    fields = {"tsk": np.full((1, 3), 298.0, np.float32), "snow": snow, "isnowxy": np.array([[0, 0, -1]]),
              **{name: started.copy() for name in skins}}
    monkeypatch.setattr(wrf_exact, "ENABLED", exact)
    monkeypatch.setattr(vegetation, "climatology", lambda static, now: 0.5)
    monkeypatch.setattr(vegetation, "yearly_range_on_card", lambda fields, static: None)
    monkeypatch.setattr(runtime, "declared_constant_glw", lambda exp: None)
    monkeypatch.setattr(landuse, "surface_leaf_area", lambda cfg, lai, now: None)
    monkeypatch.setattr(landuse, "usemonalb_landuse_inputs", lambda *_: {})
    monkeypatch.setattr(landuse, "initialize_landuse", lambda *_args, **_kwargs: SimpleNamespace(
        ivgtyp=np.full((1, 3), 10)))
    monkeypatch.setattr(physics, "initialize_physics", lambda *_args, **_kwargs: SimpleNamespace(fields=fields))
    monkeypatch.setattr(cam_ozone, "cam_ozone_setup", lambda **_: None)
    monkeypatch.setattr(cam_ozone, "configure_cam_ozone", stop)
    static = {**dict.fromkeys(("GREENFRAC", "LAI12M", "LU_INDEX", "SCT_DOM")),
              "LANDMASK": np.ones((1, 3), np.float32), "TMN": np.full((1, 3), 281.0, np.float32)}
    with pytest.raises(Built):
        runtime.rebuild_child_driver_from_land_state(
            exp=SimpleNamespace(start_time=datetime(2024, 5, 21, 18)), data=None, model=None,
            initialized=SimpleNamespace(
                static_fields=static, state=SimpleNamespace(chem=None),
                grid=SimpleNamespace(latlon_mass=lambda: (np.zeros((1, 3)), np.zeros((1, 3))), cen_lat=41.0)),
            child_dc=SimpleNamespace(run=SimpleNamespace(sf_surface_physics=4), grid_id=2),
            parent_node=SimpleNamespace(clock=SimpleNamespace(elapsed_seconds=3600.0)), land={},
            landuse_attrs=_ATTRS, radiation_factory=lambda *_: None)
    for name in skins:
        # Bare ground, hail too thin for a snow layer, and a real snow cover.
        assert fields[name].tolist() == [[298.0, np.float32(273.15) if exact else 298.0, np.float32(273.15)]], name


def test_the_ice_of_a_nest_born_during_the_run_stands_on_271_kelvin(monkeypatch):
    """The static TMN is 0 K on water; the RUC ice step took it as the lowest soil level, and the run stopped."""
    from datetime import datetime

    import gpuwm.core.cam_ozone as cam_ozone
    import gpuwm.core.landuse as landuse
    import gpuwm.core.physics as physics
    import gpuwm.ingest.vegetation as vegetation
    import gpuwm.runtime as runtime

    class Given(Exception):
        pass

    def stop(*_args, **given):
        raise Given(given["tmn"])

    # Open sea, sea ice, a frozen lake, land, land ice.
    static = {"LANDMASK": np.array([[0, 0, 0, 1, 1]], np.float32), "TMN": np.array([[0, 0, 0, 281.5, 262.0]], np.float32),
              "LU_INDEX": np.array([[17, 17, 21, 10, 15]], np.float32), "SCT_DOM": np.array([[14, 14, 14, 6, 16]], np.float32),
              "GREENFRAC": None, "LAI12M": None}
    monkeypatch.setattr(vegetation, "climatology", lambda static, now: 0.5)
    monkeypatch.setattr(landuse, "surface_leaf_area", lambda cfg, lai, now: None)
    monkeypatch.setattr(landuse, "usemonalb_landuse_inputs", lambda *_: {})
    monkeypatch.setattr(landuse, "initialize_landuse", lambda *_args, **_kwargs: SimpleNamespace(
        ivgtyp=np.array([[17, 15, 15, 10, 15]], np.int32)))
    monkeypatch.setattr(runtime, "declared_constant_glw", lambda exp: None)
    monkeypatch.setattr(physics, "initialize_physics", stop)
    monkeypatch.setattr(cam_ozone, "cam_ozone_setup", lambda **_: None)
    with pytest.raises(Given) as given:
        runtime.rebuild_child_driver_from_land_state(
            exp=SimpleNamespace(start_time=datetime(2024, 2, 3)), data=None, model=None,
            initialized=SimpleNamespace(
                static_fields=static, state=SimpleNamespace(chem=None),
                grid=SimpleNamespace(latlon_mass=lambda: (np.zeros((1, 5)), np.zeros((1, 5))), cen_lat=46.0)),
            child_dc=SimpleNamespace(run=SimpleNamespace(sf_surface_physics=3), grid_id=2),
            parent_node=SimpleNamespace(clock=SimpleNamespace(elapsed_seconds=600.0)),
            land={"tsk": np.full((1, 5), 271.75, np.float32)},
            landuse_attrs=_ATTRS, radiation_factory=lambda *_: None)
    assert np.asarray(given.value.args[0], np.float32).tolist() == [
        [271.75, np.float32(271.4), np.float32(271.4), 281.5, 262.0]]
