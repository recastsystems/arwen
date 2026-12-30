"""Check the ARW surface amounts and the RUC density that they produce."""

import numpy as np
import pytest

from gpuwm.core import ruc
from gpuwm.core.physics_inventory import microphysics_scratch_slots
from gpuwm.core.ruc_runtime import _ruc_hail_forcing
from gpuwm.core.surface_forcing import SurfacePrecipitationForcing


def _amount(mm):
    return np.array([mm], dtype=np.float32)


def _forcing(total, snow, graupel, hail):
    return SurfacePrecipitationForcing(
        rain_convective=_amount(0), rain_nonconvective=_amount(total),
        rain_shallow_convective=_amount(0), snow_nonconvective=_amount(snow),
        graupel_nonconvective=_amount(graupel), hail_nonconvective=_amount(hail))


def _partition(fields, forcing):
    return ruc._ruc_arw_precipitation_partition(
        fields["rainbl"], forcing.rain_nonconvective, forcing.snow_nonconvective,
        forcing.graupel_nonconvective, fields["sr"], _amount(295), np.float32(1))


@pytest.mark.parametrize("mp", [7, 9, 18, 24, 26, 27, 56])
def test_hail_is_an_increment_of_total_and_a_component_of_frozen(mp, monkeypatch):
    from gpuwm import numerics

    monkeypatch.setattr(numerics, "mode", lambda: "fast")
    monkeypatch.delenv("GPUWM_NTU_WITHOUT", raising=False)
    assert ("hailncv", "mp_hailncv") in microphysics_scratch_slots(mp)
    # 4 mm liquid, 1 snow, 1 graupel, 2 hail. UDM includes hail in
    # SNOWNCV. SR can be zero after a dry last substep. Add 2 mm convection.
    forcing = _forcing(8, 3 if mp == 27 else 1, 1, 2)
    fields = {"rainbl": _amount(10), "sr": _amount(0)}
    fields, bound = _ruc_hail_forcing(fields, forcing, mp, arrays=np)
    assert fields["sr"][0] == .5
    liquid, solid, snow, dense, ice, conv = _partition(fields, bound)
    np.testing.assert_allclose([liquid[0], solid[0]], [.006, .004])
    assert (snow[0], dense[0], ice[0], conv[0]) == (.25, .75, 0, 0)
    assert forcing.graupel_nonconvective[0] == 1
    assert forcing.hail_nonconvective[0] == 2
    assert forcing.snow_nonconvective[0] == (3 if mp == 27 else 1)


def test_goddard_preserves_cloud_ice_in_frozen_residual():
    fields = {"rainbl": _amount(8), "sr": _amount(.75)}
    fields, bound = _ruc_hail_forcing(fields, _forcing(8, 0, 1, 2), 7, arrays=np)
    _, _, snow, dense, ice, _ = _partition(fields, bound)
    assert (snow[0], dense[0], ice[0]) == (0, .5, .5)


@pytest.mark.parametrize("last_sr", [0, 1])
def test_goddard_uses_accumulated_frozen_mass_across_microphysics_calls(last_sr):
    # One call drops 3 mm cloud ice plus 1 mm hail, one drops 4 mm
    # rain. The last SR by itself would freeze all or none of the rain.
    fields = {"rainbl": _amount(8), "sr": _amount(last_sr),
              "ruc_frozen_ncv": _amount(4)}
    fields, bound = _ruc_hail_forcing(fields, _forcing(8, 0, 0, 1), 7, arrays=np)
    liquid, solid, snow, dense, ice, _ = _partition(fields, bound)
    np.testing.assert_allclose([liquid[0], solid[0]], [.004, .004])
    assert (snow[0], dense[0], ice[0]) == (0, .25, .75)


def test_only_corrected_ruc_goddard_has_the_extra_plane():
    from dataclasses import replace

    from gpuwm.config import RunConfig
    from gpuwm.core.preflight import physics_field_names_2d
    from gpuwm.ingest.wrfrst import fields_restore_plan

    cfg = RunConfig(nx=24, ny=24, nz=8, dx=3000., dy=3000., ztop=10000.,
                    dt=6., run_seconds=60., moist=True, mp_physics=7,
                    sf_surface_physics=3, num_soil_layers=9, sf_sfclay_physics=1,
                    bl_pbl_physics=1, ruc_hail_melt=True)
    field = "ruc_frozen_ncv"
    assert field in physics_field_names_2d(cfg)
    assert fields_restore_plan(field, {"RAINNCV", "SR"}, cfg)[0] == "rebuilt"
    for other in (replace(cfg, ruc_hail_melt=False), replace(cfg, mp_physics=18),
                  replace(cfg, sf_surface_physics=2, num_soil_layers=4)):
        assert field not in physics_field_names_2d(other)


@pytest.mark.parametrize("mode", ["strict", "fast"])
def test_native_ntu_total_is_liquid_only(monkeypatch, mode):
    from gpuwm import numerics

    monkeypatch.setattr(numerics, "mode", lambda: mode)
    if mode == "fast":
        monkeypatch.setenv("GPUWM_NTU_WITHOUT", "NTU_GROUND_GETS_ALL")
    fields = {"rainbl": _amount(6), "sr": _amount(.5)}
    fields, bound = _ruc_hail_forcing(fields, _forcing(4, 1, 1, 2), 56, arrays=np)
    assert (bound.rain_nonconvective[0], fields["rainbl"][0]) == (8, 10)
    liquid, solid, snow, dense, ice, conv = _partition(fields, bound)
    np.testing.assert_allclose([liquid[0], solid[0]], [.006, .004])
    assert (snow[0], dense[0], ice[0], conv[0]) == (.25, .75, 0, 0)


@pytest.mark.parametrize("mp", [6, 7, 9, 18, 24, 26, 27, 56])
def test_no_hail_leaves_every_partition_word_alone(mp):
    fields = {"rainbl": _amount(9), "sr": _amount(.537)}
    if mp == 7:
        fields["ruc_frozen_ncv"] = _amount(4)
    forcing = _forcing(7, .7, 1.2, 0)
    old = _partition(fields, forcing)
    new = _partition(*_ruc_hail_forcing(fields, forcing, mp, arrays=np))
    for a, b in zip(old, new):
        np.testing.assert_array_equal(a.view("u4"), b.view("u4"))


def test_hail_density_changes_without_creating_water():
    fields = {"rainbl": _amount(1), "sr": _amount(.5)}
    forcing = _forcing(1, 0, 0, .5)
    old = _partition(fields, forcing)
    new = _partition(*_ruc_hail_forcing(fields, forcing, 18, arrays=np))
    np.testing.assert_array_equal(old[:2], new[:2])
    for partition, expected in [(old, 125), (new, 500)]:
        inputs = dict.fromkeys(ruc.RUC_SNOW_PREP_COLUMN_INPUTS, 0)
        inputs.update(ts1d=np.full((9, 1), 295, np.float32), tabs=295, soilt=295,
                      sat=.45, alb=.2, alb_snow=.8, emiss=.97, rhosn=125, znt=.1,
                      prcpms=partition[0], newsnms=partition[1], snowrat=partition[2],
                      grauprat=partition[3], icerat=partition[4], curat=partition[5])
        result = ruc.ruc_snow_preparation(inputs, delt=1, ivgtyp=[10], iland=[10])
        assert result.rhosnfall[0] == expected
