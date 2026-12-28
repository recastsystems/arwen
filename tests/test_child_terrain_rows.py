"""The child build must be bit-identical across CPU worker counts."""
import numpy as np
import pytest

from gpuwm.core.grid import finalize_vertical_coord, make_vertical_coord
from gpuwm.ingest import cpu_backend
from gpuwm.offline_child_geography import rebalance_to_child_terrain


@pytest.mark.parametrize("opt", [1, 2])
def test_parallel_columns_match_one_worker(monkeypatch, opt):
    nz, ny, nx = 25, 201, 200
    rng = np.random.default_rng(345)
    coord = make_vertical_coord(nz, hybrid_opt=2, etac=0.2)
    finalize_vertical_coord(coord, 5000.)
    shape = (nz, ny, nx)
    inputs = dict(
        theta=rng.uniform(-5, 15, shape).astype("f4"),
        mu=rng.uniform(-100, 100, (ny, nx)).astype("f4"),
        qv=rng.uniform(0, 0.01, shape).astype("f4"),
        terrain_interpolated=rng.uniform(0., 600., (ny, nx)),
        terrain_child=rng.uniform(0., 600., (ny, nx)),
        coord=coord, p_top=5000., base_temp=290., hypsometric_opt=opt)
    monkeypatch.setattr(cpu_backend, "automatic_workers", lambda: 1)
    serial = rebalance_to_child_terrain(**inputs)
    monkeypatch.setattr(cpu_backend, "automatic_workers", lambda: 4)
    parallel = rebalance_to_child_terrain(**inputs)
    for a, b in ((serial, parallel), (serial.base, parallel.base)):
        for name, value in vars(a).items():
            if isinstance(value, np.ndarray):
                assert value.tobytes() == getattr(b, name).tobytes(), name


@pytest.mark.parametrize("opt", [1, 2])
def test_base_reconstruction_order_and_refusals(monkeypatch, opt):
    from types import SimpleNamespace

    from gpuwm.core import constants as c, portable_math as pm
    from gpuwm.offline_child import (
        OfflineChildContractError, _base_from_interpolated_initial)

    n, ny, nx = 25, 201, 200
    cfg = SimpleNamespace(nz=n, ny=ny, nx=nx, hypsometric_opt=opt)
    coord = make_vertical_coord(n, hybrid_opt=2, etac=0.2)
    top = 5000.
    finalize_vertical_coord(coord, top)
    rng = np.random.default_rng(81)
    mass = rng.uniform(91000., 93000., (ny, nx))
    pb = rng.uniform(5500., 95000., (n, ny, nx))
    phb = rng.uniform(100., 550., (n + 1, ny, nx)).cumsum(axis=0)
    initial = SimpleNamespace(
        fields=dict(MUB=mass, PB=pb, PHB=phb, P_TOP=np.array([top]),
                    ZNW=coord.znw, HGT=np.zeros((ny, nx))),
        receipt=dict(hybrid_opt=2, etac=0.2))
    if opt == 1:
        denom = (-coord.dnw[:, None, None] *
                 (coord.c1h[:, None, None] * mass[None] + coord.c2h[:, None, None]))
    else:
        upper = coord.c3f[1:, None, None] * mass[None] + coord.c4f[1:, None, None] + top
        lower = coord.c3f[:-1, None, None] * mass[None] + coord.c4f[:-1, None, None] + top
        mid = coord.c3h[:, None, None] * mass[None] + coord.c4h[:, None, None] + top
        denom = mid * pm.log(lower / upper)
    alb = (phb[1:] - phb[:-1]) / denom
    thb = alb * pb / (c.RD * pm.power(pb / c.P0, c.RCP))
    monkeypatch.setattr(cpu_backend, "automatic_workers", lambda: 4)
    _, result = _base_from_interpolated_initial(initial, cfg)
    assert alb.tobytes() == result.alb.tobytes()
    assert thb.tobytes() == result.thb.tobytes()

    pb[0, 1, 2] = np.nan
    with pytest.raises(OfflineChildContractError, match="invalid base potential temperature"):
        _base_from_interpolated_initial(initial, cfg)
    phb[-1, 0, 0] = 0.
    with pytest.raises(OfflineChildContractError, match="invalid base inverse density"):
        _base_from_interpolated_initial(initial, cfg)
