"""icloud = 2 and 3 and Kain-Fritsch's cloud feedback in the solvers beside RRTMG.

NumPy stands in for the card: each adapter runs to the point where it has its
cloud fraction (Deng's merge, which every one of them passes), and stops there.
"""
import datetime
import sys
from types import SimpleNamespace

import numpy as np
import pytest

NZ, NY, NX = 5, 2, 3
START = datetime.datetime(2026, 7, 1, 18)


class _Fraction(Exception):
    pass


def _adapter(name):
    lat = np.full((NY, NX), 40., np.float32)
    if name == "cam3":
        from gpuwm.core.cam3 import Cam3Radiation as cls
    elif name == "flg":
        from gpuwm.core.flg_radiation import FLGRadiation as cls
    elif name == "goddard":
        from gpuwm.core.radiation_composition import ColumnTableRadiation as cls
    else:
        from gpuwm.core.gsfcsw import GSFCSWShortwaveRadiation as cls
    scheme = object.__new__(cls)
    vars(scheme).update(start_time=START, latitude_deg=lat, longitude_deg=-lat,
                        column=SimpleNamespace(columns=NY*NX, layers=NZ),
                        zeros=np.zeros((NY*NX, NZ), np.float32), _state=0,
                        _ozone_of_these_columns=lambda: None)
    return scheme


@pytest.mark.parametrize("name", ["cam3", "flg", "goddard", "gsfc"])
@pytest.mark.parametrize("icloud", [1, 2, 3])
def test_the_solver_takes_the_fraction_the_run_asks_for(monkeypatch, name, icloud):
    from gpuwm.core import column_cumulus, physics, rrtmgp, solar
    monkeypatch.setitem(sys.modules, "cupy", np)

    def stop(qc, qi, fraction, **_kwargs):
        raise _Fraction(np.asarray(fraction))
    monkeypatch.setattr(column_cumulus, "merge_column_cumulus_clouds", stop)
    monkeypatch.setattr(physics, "_physics_period_seconds", lambda *a: 60.)
    monkeypatch.setattr(solar, "solar_geometry_device",
                        lambda *a, **k: (np.zeros(2, np.float32), np.ones((NY, NX), np.float32), None))
    monkeypatch.setattr(rrtmgp, "cal_cldfra2", lambda qc, qi, **k: ((qc + qi) > 1.e-6).astype(np.float32))
    for module in (rrtmgp, sys.modules.get("gpuwm.core.flg_cloud_fraction") or
                   __import__("gpuwm.core.flg_cloud_fraction", fromlist=["cal_cldfra1"])):
        monkeypatch.setattr(module, "cal_cldfra1", lambda qv, qc, *a, **k: np.full(qc.shape, .5, np.float32))
    volume = lambda value: np.full((NZ, NY, NX), value, np.float32)
    atmosphere = {key: volume(1.) for key in ("qv", "temperature", "pressure", "exner", "dz", "rho")}
    state = SimpleNamespace(elapsed_seconds=0., qv=volume(1.), qc=volume(1.e-3), qi=volume(0.),
                            qr=volume(0.), qs=volume(0.), qg=volume(0.))
    cfg = SimpleNamespace(mp_physics=6, icloud=icloud, bl_pbl_physics=1, icloud_bl=1, cu_physics=0,
                          shcu_physics=5, radt=0., radt_minutes=1., dt=6., solar_generation="wrf_480")
    adapter = _adapter(name)
    adapter.icloud = icloud
    fields = {"radiation_cldfra3": volume(.37)} if icloud == 3 else {}
    with pytest.raises(_Fraction) as got:
        adapter(atmosphere=atmosphere, fields=fields, state=state, cfg=cfg)
    assert np.allclose(got.value.args[0], {1: .5, 2: 1., 3: .37}[icloud])


def test_the_gsfc_shortwave_is_built_with_icloud_3(monkeypatch):
    from gpuwm.core import gsfcsw
    monkeypatch.setitem(sys.modules, "cupy", np)
    lat = np.full((NY, NX), 40., np.float32)
    assert gsfcsw.GSFCSWShortwaveRadiation(START, lat, lat, icloud=3, center_lat=40.).icloud == 3
