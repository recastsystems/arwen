"""WSM3, WSM5, WSM7, WDM5, WDM6 and WDM7 above 80 levels (gpuwm.core.column_lanes).

The same storm columns from the units' own arrays, compiled deep enough for
this one test, and from the workspace a deep run uses.
"""
from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.gpu

from gpuwm.core import column_lanes as lanes  # noqa: E402

NY, NX = 2, 130


@pytest.fixture
def cp():
    return pytest.importorskip("cupy")


def _storm(cp, nz, seed=11):
    rng = np.random.default_rng(seed)
    z = np.linspace(0, 1, nz + 1)
    faces = 19000.0 * (0.12 * z + 0.88 * z ** 2)
    n = NY * NX
    dz = np.repeat(np.diff(faces)[:, None], n, 1) * rng.uniform(0.98, 1.02, (nz, n))
    zm = np.cumsum(dz, 0) - 0.5 * dz
    th = 300.0 + 0.0040 * zm + 0.008 * np.maximum(zm - 12000.0, 0) + rng.uniform(-0.3, 0.3, dz.shape)
    p = 1.0e5 * np.exp(-zm / 8100.0)
    pii = (p / 1.0e5) ** 0.2857
    t = th * pii
    qs = 0.622 * 611.2 * np.exp(17.67 * (t - 273.15) / (t - 29.65)) / np.maximum(p - 611.2, 1.0)
    qv = np.clip(qs * rng.uniform(0.5, 1.15, qs.shape), 1e-7, 0.02)
    bump = lambda c, w: np.exp(-((zm - c) / w) ** 2) * rng.uniform(0, 1, n)[None]
    f = dict(theta=th, qv=qv, qc=1.5e-3 * bump(3000, 1500), qr=2.5e-3 * bump(1500, 1800), qi=4e-4 * bump(9500, 2000),
             qs=1.5e-3 * bump(7000, 2000), qg=2.5e-3 * bump(5500, 1800), qh=1.5e-3 * bump(4500, 1500),
             nn=1.0e9 * np.ones_like(th), nc=1.0e8 * bump(3000, 1500), nr=3.0e3 * bump(1500, 1800),
             w=6.0 * bump(5000, 3000), rho=p / (287.0 * t), pii=pii, pressure=p, dz=dz, t=t,
             effc=np.zeros_like(th), effi=np.zeros_like(th), effs=np.zeros_like(th), refl=np.zeros_like(th))
    volume = {k: cp.asarray(np.ascontiguousarray(a, np.float32).reshape(nz, NY, NX)) for k, a in f.items()}
    names = [c + v for c in ("rainnc", "snownc", "graupelnc", "hailnc") for v in ("", "v")] + ["sr"]
    surface = {k: cp.zeros((NY, NX), cp.float32) for k in names}
    surface["xland"] = cp.asarray(1.0 + (rng.uniform(size=(NY, NX)) > 0.5), cp.float32)
    return volume, surface


def _wsm3(v, s):
    from gpuwm.core.wsm3 import launch_wsm3
    for _ in range(3):
        launch_wsm3(v["theta"], v["qv"], v["qc"], v["qr"], v["w"], v["rho"], v["pii"], v["pressure"], v["dz"],
                    s["rainnc"], s["rainncv"], s["snownc"], s["snowncv"], s["sr"], 60.0,
                    effc=v["effc"], effi=v["effi"], effs=v["effs"])


def _wsm5(v, s):
    from gpuwm.core.column_schemes import COLUMN_SCHEMES
    from gpuwm.core.microphysics import launch_column_refl, launch_column_scheme
    row = COLUMN_SCHEMES[4]
    for _ in range(3):
        launch_column_scheme(row, v["theta"], [v[n] for n in row.species], v["rho"], v["pressure"], v["pii"], v["dz"],
                             [s[n.removeprefix("mp_")] for n in row.surface], v["effc"], v["effi"], v["effs"], 60.0)
    launch_column_refl(row, [v[n] for n in row.refl_species], v["t"], v["pressure"], v["refl"])


def _wsm7(v, s):
    from gpuwm.core import wsm_family as family
    row = family.row(24)
    species = {n: v[n] for n in row.kernel_species}
    for _ in range(3):
        family.launch_column(24, theta=v["theta"], qv=v["qv"], species=species, rho=v["rho"], pii=v["pii"],
                             pressure=v["pressure"], dz=v["dz"], surface=s, effc=v["effc"], effi=v["effi"],
                             effs=v["effs"], dt=60.0)
    family.launch_refl10cm(24, qv=v["qv"], species=species, t=v["t"], pressure=v["pressure"], refl=v["refl"])


def _wdm5(v, s):
    from gpuwm.core.refl import launch_refl10cm_wdm5
    from gpuwm.core.wdm6 import launch_wdm5
    for _ in range(3):
        launch_wdm5(*(v[n] for n in ("theta", "qv", "qc", "qr", "qi", "qs", "nn", "nc", "nr", "rho", "pii",
                                     "pressure", "dz")),
                    s["rainnc"], s["rainncv"], s["snownc"], s["snowncv"], s["sr"], 60.0,
                    effc=v["effc"], effi=v["effi"], effs=v["effs"])
    launch_refl10cm_wdm5(v["qv"], v["qr"], v["nr"], v["qs"], v["t"], v["pressure"], v["refl"])


def _wdm6(v, s):
    from gpuwm.core.wdm6 import launch_wdm6
    for _ in range(3):
        launch_wdm6(*(v[n] for n in ("theta", "qv", "qc", "qr", "qi", "qs", "qg", "nn", "nc", "nr", "rho", "pii",
                                     "pressure", "dz")), s["xland"],
                    *(s[n] for n in ("rainnc", "rainncv", "snownc", "snowncv", "graupelnc", "graupelncv", "sr")), 60.0,
                    effc=v["effc"], effi=v["effi"], effs=v["effs"])


def _wdm7(version):
    def run(v, s):
        from gpuwm.core.wdm6 import launch_wdm7
        for _ in range(3):
            launch_wdm7(*(v[n] for n in ("theta", "qv", "qc", "qr", "qi", "qs", "qg", "qh", "nn", "nc", "nr", "rho",
                                         "pii", "pressure", "dz")), s["xland"],
                        *(s[n] for n in ("rainnc", "rainncv", "snownc", "snowncv", "graupelnc", "graupelncv",
                                         "hailnc", "hailncv", "sr")), 60.0,
                        effc=v["effc"], effi=v["effi"], effs=v["effs"], version=version)
    return run


RUNS = {"wsm3": ("wsm3", _wsm3), "wsm5": ("wsm5", _wsm5), "wsm7": ("wsm7", _wsm7), "wdm5": ("wdm5", _wdm5),
        "wdm6": ("wdm6", _wdm6), "wdm7": ("wdm7", _wdm7("wrf_480")), "wdm7-481": ("wdm7", _wdm7("wrf_481"))}


def _words(cp, run, nz):
    volume, surface = _storm(cp, nz)
    run(volume, surface)
    return {k: a.get() for k, a in {**volume, **surface}.items()}


@pytest.mark.parametrize("scheme", sorted(RUNS))
@pytest.mark.parametrize("nz", (100, 150, 200))
def test_the_workspace_gives_the_frames_words(cp, monkeypatch, scheme, nz):
    unit, run = RUNS[scheme]
    before = {k: a.get() for part in _storm(cp, nz) for k, a in part.items()}
    with monkeypatch.context() as m:
        # The unit's own arrays at 250 levels: no workspace anywhere.
        m.setitem(lanes.UNITS, unit, (lanes.macro(unit), 1024))
        m.setattr(lanes, "capacity", lambda u, n: 250)
        frame = _words(cp, run, nz)
    whole = _words(cp, run, nz)
    with monkeypatch.context() as m:
        # And one chunk of 128 columns at a time.
        m.setattr(lanes, "WORKSPACE_BUDGET_BYTES", 128 * lanes.stride_bytes(unit, nz))
        assert lanes.chunk_columns(unit, nz, NY * NX) == 128
        chunks = _words(cp, run, nz)
    assert any(not np.array_equal(before[k], frame[k]) for k in ("theta", "qv", "qr"))
    assert frame["rainnc"].max() > 0.01
    for name in frame:
        assert np.isfinite(frame[name]).all(), name
        assert np.array_equal(frame[name].view(np.uint32), whole[name].view(np.uint32)), name
        assert np.array_equal(frame[name].view(np.uint32), chunks[name].view(np.uint32)), name


@pytest.mark.parametrize("scheme", ("wsm3", "wsm5", "wsm7", "wdm5", "wdm6", "wdm7"))
def test_the_workspace_leaves_the_frame_small(cp, scheme):
    """preflight prices the frame of a deep column at FRAME_BYTES."""
    from gpuwm.core import wsm_family
    from gpuwm.core.kernels import get_kernel_int_defines, get_kernel_unflushed, kernel_local_size_bytes
    entries = {"wsm5": ("wsm5_column", "wsm5_refl10cm_column"), "wsm7": ("wsm7_column", "wsm7_refl10cm_column"),
               "wdm5": ("wdm5_column", "refl10cm_wdm5_column")}.get(scheme, (scheme + "_column",))
    defines = lanes.defines(scheme, 200) + ((("WDM_HAIL", 1),) if scheme == "wdm7" else ())
    for entry in entries:
        if scheme == "wsm7":
            handle = wsm_family._function(wsm_family.row(24), entry, 200)
        else:
            handle = (get_kernel_unflushed if scheme == "wsm5" else get_kernel_int_defines)(scheme, entry, defines)
        assert kernel_local_size_bytes(handle) <= lanes.FRAME_BYTES, entry
