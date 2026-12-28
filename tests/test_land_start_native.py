"""landuse_init and the land and soil categories in Rust equal the NumPy statements they replaced, bit for bit."""
from __future__ import annotations

from datetime import datetime

import numpy as np
import pytest

from gpuwm.core import landuse
from tests import numpy_references as ref

SHAPE = (70, 90)
CODES = dict(iswater=17, islake=21, isice=15)


def _start(seed, **extra):
    rng = np.random.default_rng(seed)
    lu = rng.integers(1, 21, SHAPE)
    lu[:10], lu[10:14], lu[14] = 17, 21, 0
    soil = rng.integers(1, 17, SHAPE)
    fields = dict(soil_type=soil.astype(np.float32), xice=np.where(rng.random(SHAPE) < 0.1, rng.random(SHAPE), 0.0),
                  soil_temperature=rng.uniform(260, 300, (4, *SHAPE)), sst=rng.uniform(270, 300, SHAPE),
                  sea_ice_cells=(rng.random(SHAPE) < 0.02) if extra.pop("iced", False) else None)
    return lu, fields, rng, extra


def _equal(got, want):
    for name in want.__dataclass_fields__:
        left, right = getattr(got, name), getattr(want, name)
        if isinstance(right, np.ndarray):
            assert left.dtype == right.dtype and left.flags.c_contiguous and np.array_equal(left, right), name
        elif name != "with_sea_ice":
            assert left == right, name


@pytest.mark.parametrize("fractional", [False, True])
@pytest.mark.parametrize("monthly", [False, True])
@pytest.mark.parametrize("cen_lat,month", [(41.0, 5), (41.0, 1), (-30.0, 1)])
def test_the_land_use_start(fractional, monthly, cen_lat, month):
    lu, fields, rng, _ = _start(month, iced=monthly)
    when = datetime(2024, month, 21, 18)
    landmask = (lu != 17).astype(np.float32)
    given = dict(landmask=landmask, snow=np.where(rng.random(SHAPE) < 0.4, rng.uniform(0, 40, SHAPE), 0.0),
                 valid_time=when, cen_lat=cen_lat, mminlu="MODIFIED_IGBP_MODIS_NOAH", fractional_seaice=fractional,
                 **CODES, **fields)
    if monthly:
        percent = rng.uniform(5, 60, (12, *SHAPE))
        given.update(usemonalb=True, albbck_monthly=landuse.monthly_background_albedo(percent, landmask, when),
                     snoalb=landuse.monthly_snow_albedo(percent[3], landmask))
        assert np.array_equal(given["albbck_monthly"], ref.monthly_background_albedo(percent, landmask, when))
        assert np.array_equal(given["snoalb"], ref.monthly_snow_albedo(percent[3], landmask))
    got, want = landuse.initialize_landuse(lu, **given), ref.initialize_landuse(lu, **given)
    _equal(got, want)
    ice = rng.random(SHAPE).astype(np.float32)
    _equal(got.with_sea_ice(xice=ice), want.with_sea_ice(xice=ice))


def test_columns_that_disagree_are_settled_or_refused_alike():
    rng = np.random.default_rng(9)
    category, soil = rng.integers(1, 21, SHAPE).astype(np.int32), rng.integers(1, 17, SHAPE).astype(np.int32)
    warm, sea = np.where(rng.random(SHAPE) < 0.5, 290.0, 0.0), np.full(SHAPE, 280.0)
    for soil_temperature, sst in ((warm, sea), (None, sea), (warm, None), (None, None)):
        answers = []
        for one in (landuse, ref):
            own = category.copy(), soil.copy()
            try:
                land = one._reconcile_landmask_soil_category(
                    *own, own[0] != 17, iswater=17, isoilwater=14, soil_temperature=soil_temperature, sst=sst, shape=SHAPE)
            except ValueError as error:
                answers.append((*own, str(error)))
            else:
                answers.append((*own, land))
        assert np.array_equal(answers[0][0], answers[1][0]) and np.array_equal(answers[0][1], answers[1][1])
        assert np.array_equal(answers[0][2], answers[1][2])


def test_a_category_outside_the_table_is_refused_by_its_number():
    lu, fields, _, _ = _start(3)
    lu[40, 40] = 99
    with pytest.raises(ValueError, match="IVGTYP category 99 is outside"):
        landuse.initialize_landuse(lu, landmask=1.0, snow=0.0, valid_time=datetime(2024, 5, 1), cen_lat=40.0,
                                   mminlu="MODIFIED_IGBP_MODIS_NOAH", **CODES, **fields)
    fields["soil_type"][3, 3] = np.nan
    with pytest.raises(ValueError, match="soil_type must contain finite integer categories"):
        landuse.reconciled_soil_category(lu, **CODES, **fields)
