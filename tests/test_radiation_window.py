"""In tiles a radiation column is computed once: the later windows take it from the earlier ones."""
from dataclasses import fields as dataclass_fields
import gc
from types import SimpleNamespace
import sys
import weakref

import numpy as np
import pytest

from gpuwm.core import radiation_columns as rc
from gpuwm.core.physics import RadiationResult
from tilestream import window_bands as wb
from tilestream.spec import plan_tiles

NZ, NY, NX, HALO = 5, 131, 150, 18
SPECS = plan_tiles(NX, NY, 50, 44, HALO, False, balance_edges=True)


@pytest.fixture(autouse=True)
def on_the_processor(monkeypatch):
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(
        empty=np.empty, ones=np.ones, bool_=np.bool_, ndarray=np.ndarray, ascontiguousarray=np.ascontiguousarray))
    monkeypatch.setattr(wb, "PROOF", True)


def domain(shape, seed):
    return np.random.default_rng(seed).normal(size=shape).astype(np.float32)


PRESSURE, QV, TSK, LAT = (domain((NZ, NY, NX), 1), domain((NZ, NY, NX), 2), domain((NY, NX), 3), domain((NY, NX), 4))
EFFC, CUMULUS = domain((NZ, NY, NX), 5), domain((NZ, NY, NX), 6)


class Column:
    """A scheme of columns; like Morrison's sizes it takes the rim of its call for the rim of the domain."""

    longwave_adapter = shortwave_adapter = None

    def __init__(self, latitude):
        self.latitude_deg = self.longitude_deg = latitude
        self.update_count, self.seen, self._columns = 0, [], None

    def ring(self, ny, nx):
        ring = np.zeros((ny, nx), bool)
        ring[[0, -1]] = ring[:, [0, -1]] = True
        return ring

    def __call__(self, *, atmosphere, fields, state, cfg):
        p, tsk = atmosphere["pressure"], fields["tsk"]
        _, ny, nx = p.shape
        assert self.latitude_deg.shape == tsk.shape == (ny, nx) == state.effc.shape[1:]
        assert state.scratch((3, ny, nx), "work").shape == (3, ny, nx) and fields["soil"].shape == (4, ny, nx)
        self.seen.append(ny * nx if self._columns is None else self._columns.size)
        heat = np.cumsum(p * atmosphere["cumulus_feedback"]["qc_cu"], axis=0) + state.effc * tsk + self.latitude_deg
        heat[:, self.ring(ny, nx)] = 0.0
        down = heat.sum(axis=0) + state.p_top
        self.update_count += 1
        result = RadiationResult(rthratenlw=heat, rthratensw=heat * 2, swdown=down, glw=down + 1, gsw=down,
                                 boundary_fluxes={"lwupt": down * 3})
        if self._columns is not None:
            for array in {id(a): a for a in rc.result_arrays(result, (ny, nx)).values()}.values():
                skipped = np.ones(ny * nx, bool)
                skipped[self._columns] = False
                array.reshape(*array.shape[:-2], -1)[..., skipped] = 0
        return result


class ByColumns(Column):
    def computing_columns(self, columns):
        from contextlib import contextmanager

        @contextmanager
        def block():
            self._columns = np.asarray(columns)
            yield
            self._columns = None
        return block()


class Cut(Column):
    def cut_to(self, cut, shape):
        from copy import copy
        local = copy(self)
        local.ring = lambda ny, nx: cut(self.ring(*shape))
        return local


class Composed(Column):
    """Two spectra, each with the window's latitudes of its own."""

    def __init__(self, latitude):
        super().__init__(latitude)
        self.longwave_adapter, self.shortwave_adapter = Cut(latitude), Cut(latitude)
        self.seen = self.longwave_adapter.seen

    def __call__(self, **call):
        long, short = self.longwave_adapter(**call), self.shortwave_adapter(**call)
        long.rthratensw = short.rthratensw
        return long


@pytest.fixture(params=[(ByColumns, "columns"), (Cut, "crop"), (Composed, "crop")], ids=lambda p: p[0].__name__)
def adapter(request, monkeypatch):
    kind, way = request.param
    for one in {kind, Cut} if kind is Composed else {kind}:
        monkeypatch.setitem(rc.ROADS, (one.__module__, one.__name__), way)
    return kind


def window(array, spec):
    return array[..., spec.cj0:spec.cj0 + spec.cny, spec.ci0:spec.ci0 + spec.cnx].copy()


class State:
    p_top = 5.0

    def __init__(self, cut):
        self.effc, self._cut = cut(EFFC), cut

    def scratch(self, shape, name):
        assert shape == (3, *self.effc.shape[1:])
        return np.zeros(shape, np.float32)


def call(radiation, cut, **more):
    return rc.call_radiation(
        radiation, atmosphere={"pressure": cut(PRESSURE), "qv": cut(QV), "cumulus_feedback": {"qc_cu": cut(CUMULUS)}},
        fields={"tsk": cut(TSK), "soil": np.repeat(cut(TSK)[None], 4, 0)}, state=State(cut), cfg=None, **more)


def test_each_column_is_computed_once_and_every_window_has_the_domain_s_words(adapter):
    whole = rc.result_arrays(call(adapter(LAT), lambda a: a.copy()), (NY, NX))
    bands = wb.WindowBands(SPECS, {"radiation": (None, 1)}, xp=np)
    buffers = [adapter(window(LAT, SPECS[0])) for _ in range(2)]
    bands.begin()
    for k, spec in enumerate(SPECS):
        radiation = buffers[k % 2]
        for item in (radiation, radiation.longwave_adapter, radiation.shortwave_adapter):
            if item is not None:
                item.latitude_deg = item.longitude_deg = window(LAT, spec)
        with bands.window(k):
            result = call(radiation, lambda a: window(a, spec), bands=bands.groups["radiation"], key=(60.0, 1))
        got = rc.result_arrays(result, (spec.cny, spec.cnx))
        assert set(got) == set(whole) and result.gsw is result.swdown
        right = np.s_[..., bool(spec.cj0):spec.cny - (spec.cj0 + spec.cny < NY),
                      bool(spec.ci0):spec.cnx - (spec.ci0 + spec.cnx < NX)]
        for name, value in got.items():
            np.testing.assert_array_equal(value[right], window(whole[name], spec)[right], err_msg=f"{k} {name}")
    seen = sum(sum(b.seen) for b in buffers)
    assert seen == bands.groups["radiation"].layout.computed() < 1.05 * NX * NY < sum(s.cnx * s.cny for s in SPECS)
    counts = [b.update_count if b.longwave_adapter is None else b.longwave_adapter.update_count for b in buffers]
    assert counts == [5, 4]


def test_an_adapter_without_a_row_computes_the_whole_window():
    class Other(Column):
        pass

    bands = wb.WindowBands(SPECS, {"radiation": (None, 1)}, xp=np)
    radiation = Other(window(LAT, SPECS[1]))
    with bands.window(1):
        call(radiation, lambda a: window(a, SPECS[1]), bands=bands.groups["radiation"])
    assert radiation.seen == [SPECS[1].cnx * SPECS[1].cny] and not bands.nbytes()


def test_a_cumulus_cloud_is_still_known_as_merged():
    from gpuwm.core.cloud_fraction import _RadiationMoistureView
    cut = lambda a: a[..., 2:4, 1:3] if getattr(a, "shape", ())[-2:] == (NY, NX) else a
    view = _RadiationMoistureView(State(lambda a: a), PRESSURE, QV)
    small = rc._cut_state(view, cut, (NY, NX))
    assert isinstance(small, _RadiationMoistureView) and small.p_top == 5.0
    np.testing.assert_array_equal(small.qc, PRESSURE[:, 2:4, 1:3])
    np.testing.assert_array_equal(small.effc, EFFC[:, 2:4, 1:3])
    with pytest.raises(AttributeError):
        small.nothing


def test_the_ring_without_microphysics_stays_the_window_s():
    from gpuwm.core.rrtmgp import RRTMGPRadiation
    radiation = object.__new__(RRTMGPRadiation)
    cfg = SimpleNamespace(specified=True, nested=False, spec_zone=1)
    shape, rows, cols = (12, 10), slice(6, 12), slice(4, 10)
    local = radiation.cut_to(lambda a: a[..., rows, cols], shape)
    inside = np.zeros(shape, bool)
    inside[1:-1, 1:-1] = True
    np.testing.assert_array_equal(local._microphysics_columns(cfg, 6, 6), inside[rows, cols].reshape(-1))
    assert local._microphysics_columns(SimpleNamespace(), 6, 6) is None


def test_every_scheme_has_an_answer():
    """Each selector that makes an engine: its settings and its engine agree on whether a window shares columns."""
    names = {name for _, name in rc.ROADS}
    assert names == {"RRTMGLegacyRadiation", "RRTMGPRadiation", "RRTMLongwaveRadiation", "DudhiaShortwaveRadiation",
                     "RRTMDudhiaRadiation", "ComposedRadiation"}
    base = dict(ra_physics=0, ra_rrtmg_variant="rte-rrtmgp", aer_ra_feedback=0)
    shares = lambda lw, sw, **more: rc.scheme_shares(SimpleNamespace(**{**base, **more}, ra_lw_physics=lw,
                                                                    ra_sw_physics=sw))
    assert all(shares(*pair) for pair in ((4, 4), (1, 1), (4, 1), (1, 4), (4, 0), (0, 1)))
    assert not any(shares(*pair) for pair in ((0, 0), (3, 3), (5, 5), (7, 7), (99, 99), (31, 0), (1, 2), (4, 2)))
    assert not shares(4, 4, aer_ra_feedback=1)
    legacy = dict(ra_rrtmg_variant="rrtmg_legacy")
    assert shares(4, 4, **legacy) and not shares(1, 4, **legacy)


def test_the_price_counts_every_array_a_result_can_hold():
    cfg = SimpleNamespace(nz=NZ, ra_physics=0, ra_lw_physics=4, ra_sw_physics=4, ra_rrtmg_variant="rte-rrtmgp",
                          aer_opt=3)
    fields = wb._radiation_fields(cfg)
    dicts = {"flux_diagnostics": 0, "aerosol2d": 4, "boundary_fluxes": 16, "spectral_surface": 4}
    volumes = {"rthratenlw", "rthratensw", "cldfra", "rthraten_total", "aod5503d"}
    names = [item.name for item in dataclass_fields(RadiationResult)]
    assert sum(f.levels == NZ for f in fields) == len(volumes)
    assert sum(f.levels == 1 for f in fields) >= sum(dicts.get(name, 1) for name in names if name not in volumes)


def test_the_arrays_of_a_radiation_call_go_with_its_result():
    """A window of 242 x 201 kept 95 MiB more on the card after every call, until Python looked for rings: a main domain
    whose plan filled the card stopped in the radiation call of step 264."""
    made, shape, slices = [], (40, 50), (slice(3, 30), slice(5, 44))

    def empty(*args, **kwargs):
        array = np.empty(*args, **kwargs).view(Kept)
        made.append(weakref.ref(array))
        return array

    class Kept(np.ndarray):
        """An array that can be asked for when it is gone."""

    sys.modules["cupy"].empty = empty
    air = dict(pressure=PRESSURE[:, :40, :50], cumulus_feedback=dict(qc_cu=CUMULUS[:, :40, :50]))
    ground = dict(tsk=TSK[:40, :50], soil=np.zeros((4, *shape), np.float32))
    state = SimpleNamespace(effc=EFFC[:, :40, :50], p_top=5.0, scratch=lambda size, name: np.zeros(size, np.float32))
    was = gc.isenabled()
    gc.disable()
    try:
        for _ in range(3):
            result = rc._on_rectangle(Column(LAT[:40, :50]), slices, shape, atmosphere=air, fields=ground, state=state,
                                      cfg=None)
            assert result.rthratenlw.shape == (NZ, *shape) and result.boundary_fluxes["lwupt"].shape == shape
            assert result.swdown is result.gsw, "one array under two names stays one"
            del result
            alive = sum(ref() is not None for ref in made)
            assert made and not alive, f"{alive} of {len(made)} arrays outlive the call's result"
    finally:
        if was:
            gc.enable()
