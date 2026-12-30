"""mu_relax_version = "wrf_481": the pull of the column mass toward the boundary data as WRF 4.8.1 has it.

WRF up to 4.8.0 relaxes the column mass in the first of the step's three stages only and brings it in through the model
top; WRF 4.8.1 keeps the pull in every stage and out of omega.  The referee is v4.8.1's own compiled advance_mu_t
(tools/smallstep_wrf471_oracle/release_481.py) on real states with a pull in the relaxed rows.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_gpu
from gpuwm.core import wrf_later
from gpuwm.wrf_exact import ENABLED as WRF_EXACT

FIXTURE = Path(__file__).parent / "data/wrf471_smallstep/wrf481-mass.npz"
CASES = ("real_evolved", "steep_terrain", "map_extremes", "real_initial")
RELAX_ZONE = 3


def test_every_form_of_the_acoustic_step_holds_the_later_statements():
    """The compact, retained and streamed columns are the kept forms with the later omega, and only that."""
    from gpuwm.core import acoustic_columns as cols

    unit = wrf_later.unit("acoustic", "wrf_481")
    kept = wrf_later.source("acoustic")
    assert wrf_later.source(unit) == wrf_later.edited(unit, kept) != kept
    statement, later, _ = wrf_later.UNITS[unit][2][-1]
    for form in (cols._compact_source, cols._stage_source, cols._retained_columns,
                 lambda *u: cols._streamed_step(False, *u)[0], lambda *u: cols._streamed_step(True, *u)[0]):
        assert statement in form() and later in form(unit)
        held = form()
        for old, new, _ in wrf_later.UNITS[unit][2]:
            held = held.replace(old, new)
        assert form(unit) == held


def test_the_key_is_read_only_where_there_are_boundary_data():

    run = lambda **kw: SimpleNamespace(**{**dict(specified=False, nested=False, mu_relax_version="wrf_481"), **kw})
    assert wrf_later.acoustic(run(specified=True)) == wrf_later.acoustic(run(nested=True)) == "acoustic_wrf481"
    assert wrf_later.acoustic(run()) == wrf_later.acoustic(run(specified=True, mu_relax_version="wrf_480")) == "acoustic"
    for values, stays in ((dict(specified=True), True), (dict(nested=True), True), (dict(), False),
                          (dict(specified=True, mu_relax_version="wrf_480"), False)):
        settings = {**dict(specified=False, nested=False, mu_relax_version="wrf_481"), **values}
        wrf_later.drop_unread(settings)
        assert ("mu_relax_version" in settings) is stays


def _mass_update(case, name, kernel, threads, fast):
    """One launch of a form of advance_mu_th[_msf] on the state ``name``, its results in WRF's quantities."""
    import cupy as cp
    from gpuwm.ingest.lateral_bc import add_relaxed_mass_heat

    host = lambda key: case[f"{name}__{key}"]
    g = {key.split("__")[1]: cp.asarray(case[key]) for key in case.files if key.startswith(name + "__")}
    nz, ny, nx = g["thp"].shape
    dx, dy, dtau = host("spacing")
    rmu = g["relax"] + g["ring"]
    th, rth, thb = g["th_pp"].copy(), g["native_ft"].copy(), cp.full((nz,), 300.0, dtype="f4")
    mu, layers = g["mu_pp"].copy(), g["c1h"][:, None, None]
    if not WRF_EXACT:
        # The default forms carry full theta: the 300 K of the mass before the step, of what the step's own winds bring in,
        # and of the pull (add_relaxed_mass_heat, what the forecast launches).
        th += 300.0 * layers * mu
        rth += 300.0 * layers * g["own_mass"] / g["msft"]
        add_relaxed_mass_heat(rth, g["relax"], g["c1h"], g["msft"], 1, RELAX_ZONE)
    mudf, ww = cp.zeros((ny, nx), "f4"), cp.zeros((nz + 1, ny, nx), "f4")
    old = [cp.zeros((ny, nx), "f4"), cp.zeros((nz, ny, nx), "f4"), cp.zeros((nz, ny, nx), "f4")]
    p = cp.zeros((nz, ny, nx), "f4")
    mapped = bool((host("msft") != 1.0).any())
    maps = (g["msft"], g["msfu"], (1.0 / g["msfv"]).astype("f4") if WRF_EXACT else g["msfv"]) if mapped or fast else ()
    head = (g["u_pp"], g["v_pp"], g["u"], g["v"], g["mup"], mu, old[0], rmu, mudf, np.int32(1), g["thp"], thb, th, old[1], rth,
            ww, *((g["ww_ref"],) if WRF_EXACT else ()), p, old[2], g["dnw"], g["rdnw"], g["fnm"], g["fnp"], g["c1h"], g["c2h"],
            g["mub2d"], *maps)
    if fast:
        head += (cp.zeros((ny, nx), "f4"), np.int32(1))
    f = np.float32
    kernel("advance_mu_th_msf_fast" if fast else "advance_mu_th_msf" if mapped else "advance_mu_th", (nz, ny, nx))(
        ((ny * nx + threads - 1) // threads,), (threads,),
        head + (f(1.0 / dx), f(1.0 / dy), f(dtau), np.int32(0), *map(np.int32, (nz, ny, nx, 1, 1, 1))))
    if not WRF_EXACT:
        th -= 300.0 * layers * mu
    got = dict(mu_pp=mu, mudf=mudf, ww_pp=ww, th_pp=th)
    return {key: cp.asnumpy(value) for key, value in got.items()}, {key: host("wrf_" + key) for key in got}


def _forms(unit):
    from gpuwm.core import arwen_plus_acoustic, wrf_later
    plain = lambda name, shape: wrf_later.get_kernel(unit, name, shape=shape if name != "advance_mu_th" else ())
    bare = lambda name, shape: wrf_later.get_kernel(unit, name)
    plus = lambda name, shape: arwen_plus_acoustic.get_acoustic_kernel(name, unit)
    return {"plain": (plain, 256, False), "fast": (bare, 128, True), "arwen+": (plus, 256, False),
            "arwen+ fast": (plus, 128, True)}


@requires_gpu
@pytest.mark.skipif(not WRF_EXACT, reason="word for word in strict mode")
@pytest.mark.parametrize("name", CASES)
def test_mass_omega_and_heat_are_wrf_481s_words(name):
    """Every word of mu'', the damping's tendency, omega'' and theta'' inside the outermost row; the kept text has omega and
    theta wrong."""
    inside = (..., slice(1, -1), slice(1, -1))
    differ = {}
    with np.load(FIXTURE) as case:
        for unit in ("acoustic", "acoustic_wrf481"):
            got, want = _mass_update(case, name, *_forms(unit)["plain"])
            differ[unit] = {key: int((got[key][inside].view("u4") != want[key][inside].view("u4")).sum()) for key in got}
    assert differ["acoustic_wrf481"] == dict(mu_pp=0, mudf=0, ww_pp=0, th_pp=0)
    assert differ["acoustic"]["mu_pp"] == differ["acoustic"]["mudf"] == 0
    assert min(differ["acoustic"]["ww_pp"], differ["acoustic"]["th_pp"]) > 300, differ


@requires_gpu
@pytest.mark.skipif(WRF_EXACT, reason="the default forms")
@pytest.mark.parametrize("form", ["plain", "fast", "arwen+", "arwen+ fast"])
@pytest.mark.parametrize("name", CASES)
def test_the_default_forms_follow_wrf_481(form, name):
    """The same mass, omega and heat to rounding, the heat of the pulled mass included: what is left is under a thousandth
    of what the pull itself moves.  The kept text brings the pulled mass in through the model top."""
    inside = (..., slice(1, -1), slice(1, -1))
    off = {}
    with np.load(FIXTURE) as case:
        if form != "plain" and not (case[f"{name}__msft"] != 1.0).any():
            pytest.skip("these forms are for a domain with map factors")
        for unit in ("acoustic", "acoustic_wrf481"):
            got, want = _mass_update(case, name, *_forms(unit)[form])
            off[unit] = {key: float(np.abs(got[key][inside] - want[key][inside]).max()) for key in got}
        pull = float(np.abs(case[f"{name}__relax"]).max())
        moved = dict(mu_pp=0.25 * pull, mudf=pull, ww_pp=pull, th_pp=0.25 * 300.0 * pull)
        # WRF subtracts the omega of the step's own winds at the end and the forms here never add it: a few units in its last
        # place, through a layer and times 300 K.  Map factors drawn from 0.35 to 2.5 make that omega large.
        own, deep, wide = (float(np.abs(case[f"{name}__{key}"]).max()) for key in ("own_mass", "rdnw", "msft"))
        rounding = dict(th_pp=0.25 * 300.0 * deep * wide * 3e-7 * own)
    assert all(off["acoustic_wrf481"][key] < 1e-3 * moved[key] + rounding.get(key, 0.0) for key in moved), (off, moved)
    assert off["acoustic"]["ww_pp"] > 0.5 * moved["ww_pp"], off


@requires_gpu
@pytest.mark.parametrize("version", ["wrf_480", "wrf_481"])
def test_the_pull_acts_in_every_stage(version):
    """Stage 2 and 3 of wrf_481 give the relaxed rows the first stage's pull whatever the mass has become; wrf_480 none."""
    from gpuwm.ingest.lateral_bc import apply_state_lateral_boundaries
    from test_relaxed_mass_heat_gpu import _isentropic

    state, cfg = _isentropic(mu_relax_version=version)
    for name in ("u", "v", "w", "thp", "php", "mup"):
        getattr(state, {"thp": "thp0", "php": "php0", "mup": "mup0"}.get(name, name + "0"))[...] = getattr(state, name)
    pull = []
    for stage in range(3):
        for tendency in (state.ru_t, state.rv_t, state.rw_t, state.rth_t, state.rph_t, state.rmu_t):
            tendency[...] = 0
        apply_state_lateral_boundaries(state, cfg, rk_stage=stage)
        pull.append(state.rmu_t.get())
        state.mup += 7.0
    rows = (slice(1, -1), slice(1, -1))
    assert np.abs(pull[0][rows]).max() > 1e-3 and not pull[0][4:-4, 4:-4].any()
    for later in pull[1:]:
        np.testing.assert_array_equal(later[rows], pull[0][rows] if version == "wrf_481" else 0.0)
        np.testing.assert_array_equal(later[0], pull[0][0])


@requires_gpu
@pytest.mark.parametrize("name", sorted(wrf_later.UNITS))
def test_a_later_unit_takes_no_more_local_memory_than_the_text_it_comes_from(name):
    """The memory plan prices a later unit by the kept one's frame: a larger one would take card memory the plan lacks."""
    import re

    from cupy_backends.cuda.api import driver
    from gpuwm.core.kernels import get_kernel

    def frame(kernel):
        return driver.funcGetAttribute(3, getattr(kernel, "kernel", kernel).ptr)   # CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES

    kept = wrf_later.kept(name)
    entries = sorted(set(re.findall(r'extern\s+"C"\s+__global__\s+void\s+(\w+)\s*\(', wrf_later.source(name))))
    read = 0
    for entry in entries:
        try:
            base = frame(get_kernel(kept, entry))
        except Exception as error:   # an entry point only strict numerics compiles
            if "NOT_FOUND" not in str(error):
                raise
            continue
        assert frame(wrf_later.module(name).get_function(entry)) <= base, entry
        read += 1
    assert read >= 2
