"""Radiation receives the two ice-mosaic emissions without changing the live skin."""
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.core import physics, ruc_tier


def _fields():
    tf = np.float32(273.15)
    bare = np.full((1, 8), 295.9, np.float32)
    cover = np.array([[.2055, 0., 1., .3, .2, .2, .2, .2]], np.float32)
    skin = bare - cover * (bare - tf)
    skin[0, 3] = 290.  # ordinary pack with a different skin
    ice = np.full_like(skin, tf)
    ice[0, 4] = 271.
    mass = cover * 40
    mass[0, 5] = 0
    land = np.ones_like(skin)
    land[0, 6] = 2
    sea_ice = np.zeros_like(skin)
    sea_ice[0, 7] = 1
    return dict(tsk=skin, tslb=bare[None], soilt1=ice, snowc=cover, snow=mass,
                ruc_hail_pack=mass.copy(),
                xland=land, xice=sea_ice, hfx=bare.copy(), emiss=land.copy())


def _capture(fields, *, on=True, land=3, lw=4, closure=False):
    class Captured(Exception):
        pass

    def observe(**kwargs):
        raise Captured(kwargs["fields"])

    driver = object.__new__(physics.PhysicsDriver)
    driver.fields = fields
    driver.ra_lw_physics = lw
    driver.cumulus_callable = None
    driver.radiation_callable = observe
    driver.call_counts = {"radiation": 1}
    cfg = SimpleNamespace(ruc_hail_melt=on, sf_surface_physics=land,
                          ruc_snow_closure=closure, sf_lake_physics=0,
                          icloud=0, cu_rad_feedback=False)
    with pytest.raises(Captured) as captured:
        driver._run_radiation({}, SimpleNamespace(elapsed_seconds=0.0), cfg)
    return captured.value.args[0]


def test_mixed_longwave_matches_tile_energy_and_preserves_live_skin(monkeypatch):
    monkeypatch.setattr(ruc_tier, "heat_books", lambda: False)
    fields = _fields()
    before = fields["tsk"].copy()
    seen = _capture(fields)
    out = seen["tsk"]
    assert out.dtype == before.dtype and out.shape == before.shape
    assert all(seen[k] is fields[k] for k in fields if k != "tsk")
    np.testing.assert_array_equal(fields["tsk"], before)
    np.testing.assert_array_equal(out[0, 1:], before[0, 1:])
    f = float(fields["snowc"][0, 0])
    expected = (1-f) * float(fields["tslb"][0, 0, 0])**4 + f * float(fields["soilt1"][0, 0])**4
    assert float(out[0, 0])**4 == pytest.approx(expected, rel=5.e-7)
    assert out[0, 0] > before[0, 0]


@pytest.mark.parametrize("options", [dict(on=False), dict(land=2), dict(lw=0), dict(closure=True)])
def test_other_routes_keep_their_own_skin(options):
    fields = _fields()
    assert _capture(fields, **options) is fields


def test_untagged_snow_keeps_its_skin_even_at_the_mosaic_mean(monkeypatch):
    monkeypatch.setattr(ruc_tier, "heat_books", lambda: False)
    fields = _fields()
    fields["ruc_hail_pack"].fill(0)
    np.testing.assert_array_equal(_capture(fields)["tsk"], fields["tsk"])


def test_independent_heat_solver_keeps_its_skin(monkeypatch):
    monkeypatch.setattr(ruc_tier, "heat_books", lambda: True)
    fields = _fields()
    assert _capture(fields) is fields
