"""What the fused TEMPO hands over: rain and hail of a step with several calls, hail of two domains, radii that are not due.

The breakages these prevent, each seen on the first fast form of HRRR-Next: the fused runtime's surface fields are views
of one kept buffer, so that (1) with two calls in a step the second had overwritten the first before they were added
(1 mm and 3 mm of rain gave 6 mm, hail of 10 mm and 2 mm gave 2 mm); (2) a second domain of the same size that stepped
before the first one's hail was read gave the first its own (12 mm read as 34 mm); (3) radii that were not asked for were
overwritten with what the ordinary column's work block held; (4) a host that wanted the fused TEMPO for one suite turned
it on for every suite of the process.
"""
from __future__ import annotations

import threading
import types

import numpy as np
import pytest

from conftest import requires_gpu


@pytest.fixture(autouse=True)
def _fast_process(monkeypatch):
    from gpuwm import numerics
    from gpuwm.wrf_exact import ENABLED
    if ENABLED:
        pytest.skip("strict numerics refuses the switch")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setattr(numerics, "_mode", "fast")


class _KeptBuffer:
    """A runtime that hands out views of one buffer, as the fused one does, with the amounts of two calls."""

    def __init__(self, *calls):
        import cupy as cp
        from gpuwm.core.tempo_runtime import SURFACE_DIAGS
        self.names, self.calls, self.buffer = SURFACE_DIAGS, list(calls), cp.empty((len(SURFACE_DIAGS), 1, 4), cp.float32)

    def step(self, fields, dt, cfg, **kwargs):
        self.buffer[...] = self.calls.pop(0)
        return {"surface": dict(zip(self.names, self.buffer)), "column": {}}


@requires_gpu
def test_two_calls_in_a_step_are_added_and_their_hail_is_the_larger():
    from gpuwm.core import tempo
    from gpuwm.core.tempo_runtime import TempoConfig
    for first, second in ((1.0, 3.0), (10.0, 2.0)):
        got = tempo._substepped(_KeptBuffer(first, second), {}, 120.0, 2, TempoConfig(), None, None, None, None, {})["surface"]
        for name in tempo._SUMMED_SURFACE:
            assert float(got[name].max()) == first + second, name
        for name in tempo._MAXED_SURFACE:
            assert float(got[name].max()) == max(first, second), name
        assert float(got["frozen_fraction"].max()) == second


@requires_gpu
def test_the_fused_runtime_over_two_calls():
    import cupy as cp
    from gpuwm.core import tempo
    from gpuwm.core.arwen_plus_tempo import ArwenPlusTempoRuntime
    from gpuwm.core.tempo_runtime import TempoConfig, TempoRuntime
    from gpuwm.tempo_assets import ensure_tempo_tables
    from test_tempo_regional_dry_gpu import DT, NZ, _case
    base, root = _case(), ensure_tempo_tables()
    rt = ArwenPlusTempoRuntime(table_dir=root, nz_max=NZ, max_work_bytes=1 << 30, version="v3.2.5")

    def start(runtime=rt):
        fields = {name: value.copy() for name, value in base[0].items()}
        eff = tuple(cp.zeros_like(base[1]) for _ in range(3))
        kwargs = dict(exner=base[1], surface_emission=base[2])
        runtime.first_call = True
        runtime.step(fields, DT, TempoConfig(), eff_out=eff, skip_coldiag=True, **kwargs)
        return fields, eff, kwargs

    fields, eff, kwargs = start()
    each = []
    for _ in range(2):
        out = rt.step(fields, DT, TempoConfig(), eff_out=eff, skip_coldiag=True, **kwargs)["surface"]
        each.append({name: value.copy() for name, value in out.items()})
    assert float(each[0]["rain_precip"].max()) > 0.0 and bool((each[0]["rain_precip"] != each[1]["rain_precip"]).any())
    again, eff2, _ = start()
    got = tempo._substepped(rt, again, 2 * DT, 2, TempoConfig(), base[1], base[2], None, None,
                            {"eff_out": eff2, "skip_coldiag": True})["surface"]
    assert bool((got["rain_precip"] == each[0]["rain_precip"] + each[1]["rain_precip"]).all())
    assert bool((got["max_hail_diameter_column"]
                 == cp.maximum(*(one["max_hail_diameter_column"] for one in each))).all())
    # Radii that are not due stay as they are, and nothing else of the step changes.
    for runtime in (rt, TempoRuntime(table_dir=root, nz_max=NZ, max_work_bytes=1 << 30, version="v3.2.5")):
        a, eff_a, _ = start(runtime)
        b = {name: value.copy() for name, value in a.items()}
        one = runtime.step(a, DT, TempoConfig(), eff_out=eff_a, skip_coldiag=True, **kwargs)["surface"]
        one = {name: value.copy() for name, value in one.items()}
        two = runtime.step(b, DT, TempoConfig(re_cloud=False, re_ice=False, re_snow=False), eff_out=(None, None, None),
                           skip_coldiag=True, **kwargs)["surface"]
        for name in a:
            assert bool((a[name].view(cp.uint32) == b[name].view(cp.uint32)).all()), (type(runtime).__name__, name)
        for name in one:
            assert bool((one[name] == two[name]).all()), (type(runtime).__name__, name)


@requires_gpu
def test_hail_of_two_domains_of_one_size(monkeypatch):
    import cupy as cp
    from gpuwm.core import wet_hail

    class Engine:
        _grid_bufs = staticmethod(wet_hail._WetHailEngine._grid_bufs)

        def run_columns(self, *, hail_out, **_):
            if hail_out is not None:
                hail_out[...] = self.radar

    class State:
        pass

    engine, kept, shape = Engine(), cp.empty((1, 4), cp.float32), (3, 1, 4)
    monkeypatch.setattr(wet_hail, "_get_engine", lambda: engine)
    for radar_every_call in (True, False):
        states = []
        for hail in (12.0, 34.0):
            state = State()
            for name in ("p", "qv", "qc", "nc", "qr", "nr", "qi", "ni", "qs", "qg", "ng", "volg", "alt"):
                setattr(state, name, cp.ones(shape, cp.float32))
            state.phb, state.php = cp.zeros((4, 1, 4), cp.float32), cp.zeros((4, 1, 4), cp.float32)
            state._radar_stage_on_refl_due = not radar_every_call
            engine.radar, kept[...] = hail, 0.0 if radar_every_call else hail
            work = cp.ones(shape, cp.float32)
            wet_hail.apply_to_arwen_state(state, types.SimpleNamespace(), 60.0, th=work, pii=work, dz=work, w_mass=work,
                                          sfc={"max_hail_diameter_column": kept}, refl_out=None, refl_10cm_due=False)
            states.append(state)
        assert [float(wet_hail.pop_last_hail_mm(state).max()) for state in states] == [12.0, 34.0], radar_every_call


def test_a_part_for_one_suite_of_the_process(monkeypatch):
    from gpuwm.core import arwen_plus
    for name in ("ARWEN_PLUS", *arwen_plus.PARTS):
        monkeypatch.delenv(name, raising=False)
    suite = arwen_plus.these_parts("ARWEN_PLUS_TEMPO", "ARWEN_PLUS_RADIATION")

    def on():
        return [name for name in arwen_plus.PARTS if arwen_plus.on(name)]

    assert on() == []
    with arwen_plus.with_parts(suite):
        assert on() == ["ARWEN_PLUS_TEMPO", "ARWEN_PLUS_RADIATION"]
        beside = []
        thread = threading.Thread(target=lambda: beside.append(on()))
        thread.start(), thread.join()
        assert beside == [[]]
        monkeypatch.setenv("ARWEN_PLUS_TEMPO", "0")
        assert on() == ["ARWEN_PLUS_RADIATION"]
        monkeypatch.setenv("ARWEN_PLUS", "0")
        assert on() == []
        monkeypatch.delenv("ARWEN_PLUS"), monkeypatch.delenv("ARWEN_PLUS_TEMPO")
    assert on() == []
    with pytest.raises(ValueError, match="no such part of ArWen.: ARWEN_PLUS_TEMPOO"):
        arwen_plus.these_parts("ARWEN_PLUS_TEMPOO")


@requires_gpu
def test_the_units_are_compiled_ahead_by_the_loaders_of_the_forecast():
    from gpuwm import kernel_prewarm
    from gpuwm.core import land_flux, mynn_v611_gpu, rad_shade, ruc_8c9f1a8_gpu, wet_hail, winter_pbl
    import cupy as cp

    for name in ("named_suite_mynn", "named_suite_land", "named_suite_stages"):
        kernel_prewarm._warm_device_loader(name)
    card = cp.cuda.runtime.getDevice()
    assert card in mynn_v611_gpu._KERNELS and card in rad_shade._JIT_MOD_CACHE
    assert ruc_8c9f1a8_gpu._get_module(card) is ruc_8c9f1a8_gpu._get_module(card)
    assert all(card in stage._get_engine()._jit_mods for stage in (land_flux, wet_hail, winter_pbl))
