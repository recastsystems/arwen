"""The microphysics schemes above 256 levels, on the card, through the production entry (gpuwm.core.microphysics.apply).

Three claims for each scheme, each against something the lift did not write:

1. Longer arrays move no bits: 200 levels give the same words through the arrays of a deeper column.
2. A deep column is the same column at 256 levels: 300 levels whose upper 44 are dry give the words of the 256-level
   column below them, and the same rain.
3. The frame the kernels really have is not above the one preflight prices.
"""
from __future__ import annotations

import os

import numpy as np
import pytest

pytestmark = pytest.mark.gpu

#: mp_physics to the entries whose frame grows with the depth, as (module, function, define or None).
SCHEMES = (1, 2, 9, 10, 11, 13, 18, 40, 56, 97)
STEPS, DT = 6, 10.0


def _column(nz):
    """Sounding and layers; the lowest 256 are the same at every depth."""
    dz = 40.0 + 0.14 * np.arange(nz)
    faces = np.concatenate([[0.0], np.cumsum(dz)])
    z = 0.5 * (faces[1:] + faces[:-1])
    return dz, faces, z


def _state(mp, nz):
    import cupy as cp
    from gpuwm.config import RunConfig
    from gpuwm.core import constants as c
    from gpuwm.core.physics import initialize_physics
    from gpuwm.core.state import DomainState
    dz, faces, z = _column(nz)
    t = np.maximum(303.0 - 6.8e-3 * z, 205.0)
    p, below = np.empty(nz), 95000.0
    for k in range(nz):
        p[k] = below * np.exp(-0.5 * dz[k] * c.G / (287.0 * t[k]))
        below *= np.exp(-dz[k] * c.G / (287.0 * t[k]))
    es = 611.2 * np.exp(17.67 * (t - 273.15) / (t - 29.65))
    qv = np.where(z < 1200.0, 0.85, np.where(z < 9000.0, 1.0, 0.2)) * 0.622 * es / np.maximum(p - es, es)
    cfg = RunConfig(nx=4, ny=1, nz=nz, dx=3000.0, dy=3000.0, ztop=float(faces[-1]), dt=DT, run_seconds=0.0,
                    moist=True, mp_physics=mp, use_theta_m=0)
    s = DomainState(cfg)

    def put(field, column):
        column = np.asarray(column, dtype=np.float32).reshape((-1,) + (1,) * (field.ndim - 1))
        field[...] = cp.asarray(np.broadcast_to(column, field.shape))
    put(s.thb, t / (p / c.P0) ** c.RCP)
    put(s.phb, faces * c.G)
    s.thp.fill(0.0)
    s.php.fill(0.0)
    put(s.p, p)
    put(s.qv, qv)
    put(s.alt, c.RD * t * (1.0 + c.RVOVRD * qv) / p)
    initialize_physics(s, cfg)
    scale = cp.asarray(np.array([0.3, 1.0, 2.0, 3.0], dtype=np.float32))
    for name, lo, hi, amount in (("qc", 1500, 7000, 1.5e-3), ("qr", 0, 5000, 1.5e-3), ("qi", 6500, 9200, 2e-4),
                                 ("qs", 3500, 9200, 1e-3), ("qg", 1500, 9000, 1.5e-3)):
        if getattr(s, name, None) is not None:
            put(getattr(s, name), amount * np.where((z > lo) & (z < hi), np.sin(np.pi * (z - lo) / (hi - lo)), 0.0))
            getattr(s, name)[...] *= scale
    for name, mass, per_kg in (("nr", "qr", 1.0e6), ("ni", "qi", 1e9), ("ns", "qs", 1e7), ("ng", "qg", 1e6)):
        if getattr(s, name, None) is not None and getattr(s, mass, None) is not None:
            getattr(s, name)[...] = getattr(s, mass) * np.float32(per_kg)
    if getattr(s, "nn", None) is not None:
        s.nn.fill(1.0e8)
    if mp == 11:                    # CAM's microphysics reads the pressures and the temperature the physics step hands it
        f = s.physics.fields
        put(f["cam_t_phy"], t)
        put(f["cam_p_hyd"], p)
        put(f["cam_p8w"], 95000.0 * np.exp(-np.concatenate(([0.0], np.cumsum(dz * c.G / (287.0 * t))))))
    return s, cfg


def _run(mp, nz):
    """The words of every changed volume and of the rain, and the water that was lost beside the rain."""
    import cupy as cp
    from gpuwm.core import microphysics
    from gpuwm.core.refl import consume_refl_10cm
    s, cfg = _state(mp, nz)
    names = [n for n in dict.fromkeys(("thp", "qv", "qc", "qr", "qi", "qs", "qg", "qh", "nr", "ni", "ns", "ng", "nh",
                                       "nc", "nn")) if getattr(getattr(s, n, None), "ndim", 0) == 3]
    water = [n for n in ("qv", "qc", "qr", "qi", "qs", "qg", "qh") if n in names]
    dz = cp.asarray(_column(nz)[0])[:, None, None]

    def column():
        return sum((getattr(s, n).astype(cp.float64) / s.alt.astype(cp.float64) * dz).sum(0) for n in water)
    before = column()
    for step in range(STEPS):
        out = microphysics.apply(s, cfg, DT, refl_10cm_due=step == STEPS - 1)
    lost = float(cp.abs(before - column() - out.rainnc.astype(cp.float64)).max())
    fields = {n: cp.asnumpy(getattr(s, n)) for n in names}
    echo = consume_refl_10cm(s)
    if echo is not None:
        fields["refl"] = cp.asnumpy(echo).copy()
    return fields, cp.asnumpy(out.rainnc).copy(), lost


def _longer_arrays(monkeypatch):
    from gpuwm.core import column_lanes, column_microphysics, lin, morrison_aero, nssl2_contract, ntu, thompson_deep
    monkeypatch.setattr(thompson_deep, "SHIPPED_CAPACITY", 128)       # 200 levels in arrays for 384
    monkeypatch.setattr(lin, "LEVEL_TIERS", (128, 264))               # Lin: the frame, not the workspace
    monkeypatch.setitem(column_lanes.UNITS, "lin", ("LIN_KMAX", 264))
    if "lin_refl" in column_lanes.UNITS:
        monkeypatch.setitem(column_lanes.UNITS, "lin_refl", ("REFL_KMAX", 264))
    monkeypatch.setattr(nssl2_contract, "FALLOUT_CAPACITY", 128)
    monkeypatch.setattr(ntu, "KMAX_TIERS", (64, 128))
    real = column_microphysics.column_kernel_row
    from dataclasses import replace
    monkeypatch.setattr(column_microphysics, "column_kernel_row", lambda mp: replace(real(mp), level_tiers=(64, 128)))


def _same(mp, name, one, other):
    """Equal words. mp 2 only where the compiler may not join a product and a sum into one rounding: it finds other pairs when
    the column arrays are in the workspace. Plain strict numerics leaves Lin's text that freedom too; GPUWM_WRF_EXACT=1 does not."""
    if mp != 2 or os.environ.get("GPUWM_WRF_EXACT") == "1":
        assert np.array_equal(one.view(np.uint32), other.view(np.uint32)), name
    else:
        assert np.abs(one - other).max() <= 1.0e-3 * np.abs(one).max(), name


@pytest.mark.parametrize("mp", SCHEMES)
def test_longer_arrays_move_no_bits(mp, monkeypatch):
    from gpuwm.core import kernels
    shipped, rain, _ = _run(mp, 200)
    compiled = []
    real = kernels.module_source_int_defines
    monkeypatch.setattr(kernels, "module_source_int_defines",
                        lambda name, defines, **kw: compiled.append((name, defines)) or real(name, defines, **kw))
    _longer_arrays(monkeypatch)
    longer, rain_longer, _ = _run(mp, 200)
    for name in shipped:
        _same(mp, name, shipped[name], longer[name])
    _same(mp, "rain", rain, rain_longer)
    assert rain.max() > 0.0
    if mp in (1, 2, 9, 10, 18, 56):
        assert any(value > 256 for _, defines in compiled for _, value in defines), compiled


@pytest.mark.parametrize("mp", SCHEMES)
def test_300_levels_are_the_same_column_at_256(mp):
    shallow, rain, _ = _run(mp, 256)
    deep, rain_deep, lost = _run(mp, 300)
    assert np.isfinite(rain_deep).all() and rain_deep.max() > 0.0
    for name in shallow:
        # The uppermost layers of the 256-level column close it; the storm ends 100 levels below them.
        assert np.isfinite(deep[name]).all(), name
        _same(mp, name, shallow[name][:240], deep[name][:240])
    _same(mp, "rain", rain, rain_deep)


@pytest.mark.parametrize("mp", SCHEMES)
@pytest.mark.parametrize("nz", (600, 1024))
def test_the_deepest_columns_rain(mp, nz):
    fields, rain, lost = _run(mp, nz)
    assert np.isfinite(rain).all() and rain.max() > 0.0
    for name, field in fields.items():
        assert np.isfinite(field).all(), name


@pytest.mark.parametrize("nz", (300, 600, 1024))
def test_the_price_of_the_frames(nz):
    """Every unit of DEEP_COLUMN_UNITS, NSSL and SBU-YLin: the frame the driver reports against the priced one."""
    from gpuwm.core import column_lanes, preflight, thompson_deep
    from gpuwm.core.kernels import get_kernel_int_defines, kernel_local_size_bytes
    from gpuwm.core.kernels.no_ftz import get_kernel_no_ftz
    from gpuwm.core.nssl2_contract import fallout_capacity, fallout_defines
    room = thompson_deep.capacity(nz)
    lanes = get_kernel_int_defines("lin", "lin_column", column_lanes.defines("lin", nz))
    assert 0 < kernel_local_size_bytes(lanes) <= column_lanes.FRAME_BYTES
    read = {
        "kessler": get_kernel_int_defines("kessler", "kessler_column", (("KESS_KMAX", room),)),
        "milbrandt2": get_kernel_int_defines("milbrandt2", "milbrandt2_sediment_256", (("MY2_KMAX_GENERIC", room),)),
        "morrison": get_kernel_int_defines("morrison", "mo_sediment_256", (("MORR_KMAX_GENERIC", room),)),
        "morrison_aero_refl": get_kernel_no_ftz("morrison_aero_refl", "refl10cm_morrison_aero_column", (("REFL_KMAX", nz),)),
        "gsfcgce_refl": get_kernel_int_defines("gsfcgce_refl", "gsfcgce_refl_column", (("REFL_KMAX", nz),)),
        "sbu_ylin": get_kernel_int_defines("sbu_ylin", "sbu_ylin_column", (("SBU_KMAX", room),)),
        "nssl2": get_kernel_int_defines("nssl2", "nssl2_rain_sediment_256", fallout_defines(nz)),
    }
    for unit, kernel in read.items():
        levels = nz if unit.endswith("_refl") else fallout_capacity(nz) if unit == "nssl2" else room
        priced = 256 + 40 * room if unit == "sbu_ylin" else (preflight.nssl_deep_frame_bytes if unit == "nssl2" else preflight.deep_column_frame_bytes)(unit, levels)
        real = kernel_local_size_bytes(kernel)
        print(unit, nz, levels, "reads", real, "priced", priced)
        assert 0 < real <= priced, (unit, real, priced)
