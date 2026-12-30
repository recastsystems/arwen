"""Field work of the 3.1.4 line that a start or a moving child runs, in Rust: the words of the NumPy it replaced."""
from types import SimpleNamespace

import numpy as np
import pytest

import numpy_references as references
from gpuwm.core.landuse import lcz_as_urban
from gpuwm.core.noah import NOAH_LANDUSE_CATEGORY_IDS
from gpuwm.core.urban_tables import lcz_categories
from gpuwm.ingest import horiz, water_overlay
from gpuwm.ingest.host_arrays import cells_of, nearest_of_kind, same_or_both_lost


@pytest.mark.parametrize("kind", ["int32", "float32", "float64"])
def test_the_climate_zones_become_the_urban_category(kind):
    legend = "MODIFIED_IGBP_MODIS_NOAH"
    category = np.random.default_rng(1).integers(1, 64, (37, 53)).astype(kind)
    urban = category.dtype.type(NOAH_LANDUSE_CATEGORY_IDS[legend][0])
    folded = lcz_as_urban(category, legend)
    assert folded.dtype == category.dtype
    np.testing.assert_array_equal(folded, np.where(np.isin(category, lcz_categories(legend)), urban, category))
    assert lcz_as_urban(category, "USGS") is category


def test_the_columns_of_a_longitude_axis():
    longitude = np.arange(1440) * 0.25 - 12.3
    target = np.random.default_rng(2).uniform(-400.0, 700.0, (61, 47))
    assert horiz._regular_longitude_index(longitude, target).tobytes() == references.regular_longitude_index(
        longitude, target).tobytes()


@pytest.mark.parametrize("kind", ["float32", "float64", "int32"])
def test_two_fields_are_the_same_when_their_lost_cells_lie_together(kind):
    field = (np.random.default_rng(3).random((9, 40, 31)) * 90).astype(kind)
    pairs = [(field, field.copy()), (field, field[:-1]), (field, np.where(np.arange(31) == 30, field + 1, field))]
    if kind != "int32":
        lost, zero = field.copy(), field.copy()
        lost[3, 4, 5], zero[0, 0, 0] = np.nan, 0.0
        turned = zero.copy()
        turned[0, 0, 0] = -0.0
        pairs += [(lost, lost.copy()), (lost, field), (field, lost), (zero, turned)]
    for one, other in pairs:
        assert same_or_both_lost(one, other) == np.array_equal(one, other, equal_nan=True)


@pytest.mark.parametrize("iced", [True, False])
def test_the_water_overlay_leaves_the_ice_its_skin(monkeypatch, iced):
    rng = np.random.default_rng(4)
    shape = (43, 57)
    fields = {"LANDSEA": rng.integers(0, 2, shape).astype(np.float32), "SST": rng.random(shape),
              "SKINTEMP": rng.random(shape).astype(np.float32) + 250,
              "SEAICE": np.choose(rng.integers(0, 6 if iced else 3, shape),
                                  [0.0, 0.2, 0.49, 0.5, 1.004, 1e20]).astype(np.float32)}
    points = int((fields["LANDSEA"] < 0.5).sum())
    values, covered = rng.random(points) + 280, rng.random(points) < 0.8
    expected, rows, cols, kept = references.water_overlay(fields, values, covered, water_overlay._ICE_CELL)

    def sampled(overlay, latitude, longitude, *, workers=None):
        np.testing.assert_array_equal(latitude, rows * 0.5)
        np.testing.assert_array_equal(longitude, cols * 0.25)
        return values.copy(), covered.copy()

    monkeypatch.setattr(water_overlay, "masked_bilinear_sample", sampled)
    snapshot = SimpleNamespace(fields=fields, source_cell_latlon=lambda j, i: (j * 0.5, i * 0.25),
                               with_fields=lambda new: SimpleNamespace(fields={**fields, **new}))
    overlay = SimpleNamespace(path="x", source_format="grid", variable="sst", declared_units="K")
    rebuilt, receipt = water_overlay.apply_water_temperature_overlay(snapshot, overlay)
    for name, value in expected.items():
        assert rebuilt.fields[name].tobytes() == value.tobytes(), name
    assert receipt.get("ice_cells_keeping_their_skin", 0) == kept
    assert (receipt["water_cells"], receipt["replaced_cells"], receipt["fallback_cells"]) == (
        points, int(covered.sum()), int((~covered).sum()))


def test_the_nearest_parent_cell_of_a_kind():
    rng = np.random.default_rng(5)
    for density in (0.0005, 0.02, 0.5):
        for _ in range(6):
            kinds = np.where(rng.random((70, 90)) < density, 2, 0).astype(np.int8)
            window = (int(rng.integers(0, 20)), int(rng.integers(40, 71)), int(rng.integers(0, 30)), int(rng.integers(50, 91)))
            y, x = rng.integers(window[0] - 2, window[1] + 2, 300), rng.integers(window[2] - 2, window[3] + 2, 300)
            expected, found = (search(kinds, 2, window, y, x) for search in (references.nearest_of_kind, nearest_of_kind))
            assert (expected is None) == (found is None)
            for one, other in zip(expected or (), found or ()):
                np.testing.assert_array_equal(one, other)
    assert nearest_of_kind(kinds, 3, window, y, x) is None


def test_the_cells_of_a_mask_are_in_row_order():
    mask = np.random.default_rng(6).random((37, 53)) < 0.3
    for one, other in zip(cells_of(mask), np.nonzero(mask)):
        np.testing.assert_array_equal(one, other)
    assert [part.size for part in cells_of(np.zeros((4, 5), bool))] == [0, 0]


@pytest.mark.parametrize("kind", ["float32", "float64", "int32"])
def test_the_soil_texture_bounds(kind):
    from gpuwm.core.noah import SOIL_COLS, load_tables, pack_params
    from gpuwm.ingest.soil_downscale import soil_texture_bounds
    params = pack_params(load_tables(mminlu="MODIFIED_IGBP_MODIS_NOAH"))
    soil = np.random.default_rng(7).integers(-1, 25, (31, 44)).astype(kind)
    if kind != "int32":
        soil[3, 4], soil[5, 6] = np.nan, 2.5
    for one, other in zip(references.texture_bounds(soil, params, SOIL_COLS), soil_texture_bounds(soil, params)):
        assert one.dtype == other.dtype and one.tobytes() == other.tobytes()
