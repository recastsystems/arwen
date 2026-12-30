"""A Noah-MP start with dynamic vegetation grows its leaf carbon from the leaf area of the place and the date.

Breakage: every start built it from the allocation's 2.0 on every column, so a dveg = 2 run had the same leaves on
winter wheat and in a rain forest, whatever LAI12M or wrfinput said; and dveg = 8 from a wrfinput ran on 2.0 throughout.
"""
import sys
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_gpu
from gpuwm.config import RunConfig
from gpuwm.core import noahmp_runtime, physics

LAI = np.array([[0.3, 1.0, 2.0, 5.5]], np.float32)


def _child(monkeypatch, dveg):
    from gpuwm.offline_child_run import _initialize_child_physics

    one = np.ones((1, 4), np.float32)
    fields = {"LU_INDEX": one * 10, "LANDMASK": one, "ISLTYP": one * 6, "SNOW": one * 0, "SNOWH": one * 0, "TSK": one * 280,
              "TSLB": np.stack([one * 280] * 4), "SMOIS": np.stack([one * 0.25] * 4), "VEGFRA": one * 50, "TMN": one * 281,
              "LAI": LAI}
    shapes = {name: (3, 1, 4) for name in noahmp_runtime.NOAHMP_STATE_SNOW_3D}
    shapes.update({name: (7, 1, 4) for name in noahmp_runtime.NOAHMP_STATE_SNOWSOIL_3D},
                  tslb=(4, 1, 4), smois=(4, 1, 4), sh2o=(4, 1, 4))

    def attach(child, config, **kwargs):
        slab = {name: np.zeros(shapes.get(name, (1, 4)), np.float32)
                for name in (*noahmp_runtime._COLD_START_SLAB, "lfmassxy", "rtmassxy", "stmassxy", "woodxy", "stblcpxy",
                             "fastcpxy")}
        for name, source in (("tsk", "TSK"), ("ivgtyp", "LU_INDEX"), ("isltyp", "ISLTYP"), ("tslb", "TSLB"),
                             ("smois", "SMOIS")):
            slab[name][...] = fields[source]
        slab["lai"][...] = kwargs.get("noahmp_leaf_area", 2.0)      # initialize_physics' allocation
        noahmp_runtime.cold_start_on_host(slab, params=noahmp_runtime.NoahmpRuntimeParameters(dveg=dveg),
                                          dzs=(0.1, 0.3, 0.6, 1.0))
        return SimpleNamespace(fields=slab)

    monkeypatch.setattr(physics, "initialize_physics", attach)
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(asarray=np.asarray, float32=np.float32))
    cfg = RunConfig(nx=4, ny=1, nz=2, dx=1000.0, dy=1000.0, ztop=1000.0, dt=1.0, run_seconds=30.0, ra_lw_physics=0,
                    ra_sw_physics=0, sf_surface_physics=4, dveg=dveg)
    surface = SimpleNamespace(fields=fields, identity=dict(MMINLU="MODIFIED_IGBP_MODIS_NOAH", ISWATER=17, ISLAKE=21,
                                                           ISICE=15, ISOILWATER=14))
    return _initialize_child_physics(None, cfg, SimpleNamespace(fields={"XLAT": one * 34, "XLONG": one * -93}), surface,
                                     datetime(2026, 12, 31, 18)).fields


def test_a_dynamic_start_makes_its_leaf_carbon_from_the_start_leaf_area(monkeypatch):
    got = _child(monkeypatch, 2)
    np.testing.assert_allclose(got["lfmassxy"] / got["lfmassxy"][0, 2], LAI / 2.0, rtol=1e-6)
    np.testing.assert_allclose(got["xsaixy"], np.maximum(0.1 * LAI, 0.05), rtol=1e-6)


@pytest.mark.parametrize("dveg", range(1, 10))
def test_only_the_options_that_keep_the_start_leaf_area_are_handed_it(dveg):
    cfg = SimpleNamespace(sf_surface_physics=4, dveg=dveg)
    assert bool(noahmp_runtime.start_leaf_area(cfg, LAI)) is (dveg not in (1, 3, 4))
    assert noahmp_runtime.start_leaf_area(cfg, None) == {}
    assert noahmp_runtime.start_leaf_area(SimpleNamespace(sf_surface_physics=2, dveg=dveg), LAI) == {}


@requires_gpu
def test_the_driver_starts_its_leaf_carbon_from_the_leaf_area_it_is_given(monkeypatch):
    import cupy as cp
    from functools import partial
    from test_noahmp_runtime import _build

    leaves = np.full((4, 6), 0.4, np.float32)
    leaves[:, 3:] = 4.0
    monkeypatch.setattr(physics, "initialize_physics", partial(physics.initialize_physics, noahmp_leaf_area=leaves))
    _, _, driver = _build(nx=6, ny=4, nz=10, dveg=2, water_columns=0)
    mass = cp.asnumpy(driver.fields["lfmassxy"])
    np.testing.assert_allclose(mass[:, 3:] / mass[:, :3], 10.0, rtol=1e-5)
    np.testing.assert_array_equal(cp.asnumpy(driver.fields["lai"]), leaves)
