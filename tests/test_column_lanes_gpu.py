"""The workspace form of a column unit gives the words of its frame form."""
from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.gpu

from gpuwm.core import column_lanes as lanes  # noqa: E402

N = 260


@pytest.fixture
def cp():
    return pytest.importorskip("cupy")


def _column(cp, nz, seed=7):
    """A moist, sheared, half unstable column set with some cloud."""
    rng = np.random.default_rng(seed)
    z = np.linspace(0, 1, nz + 1)
    faces = 18000.0 * (0.15 * z + 0.85 * z ** 2)
    dz = np.repeat(np.diff(faces)[:, None], N, 1) * rng.uniform(0.98, 1.02, (nz, N))
    zm = np.cumsum(dz, 0) - 0.5 * dz
    th = 296.0 + 0.0042 * zm + 6.0 * np.maximum(zm - 11000.0, 0) / 1000.0
    th[zm < 1000.0] = 299.0
    th += rng.uniform(-0.2, 0.2, th.shape)
    p = 1.0e5 * np.exp(-zm / 8200.0)
    exner = (p / 1.0e5) ** 0.2857
    t = th * exner
    qs = 0.622 * 611.2 * np.exp(17.67 * (t - 273.15) / (t - 29.65)) / p
    qv = np.clip(0.7 * qs * rng.uniform(0.8, 1.45, qs.shape), 1e-7, 0.018)
    qc = np.where((qv > 0.95 * qs) & (t > 253.0), 4e-4, 0.0)
    f = dict(dz=dz, zm=zm, th=th, p=p, exner=exner, t=t, qv=qv, qc=qc,
             qi=np.where(t < 250.0, 1e-5, 0.0), rho=p / (287.0 * t * (1 + 0.61 * qv)),
             u=4.0 + 12.0 * np.tanh(zm / 3000.0) + rng.normal(0, 0.3, dz.shape),
             v=1.0 + 3.0 * np.sin(zm / 2500.0) + rng.normal(0, 0.3, dz.shape))
    fields = {k: cp.asarray(np.ascontiguousarray(a, np.float32).reshape(nz, 2, N // 2)) for k, a in f.items()}
    sfc = dict(psfc=1.0e5, ust=0.35, tsk=302.0, chklowq=1.0, xland=1.0, sice=0.0, snow=0.0, akhs=0.02, akms=0.02,
               elflx=120.0, uz0=0.0, vz0=0.0, ht=150.0, hfx=180.0, qfx=6.0e-5, corf=9.0e-5)
    surface = {k: cp.asarray((v * rng.uniform(0.9, 1.1, (2, N // 2))).astype(np.float32)) for k, v in sfc.items()}
    for k in ("chklowq", "xland"):
        surface[k].fill(1.0)
    state = {k: cp.asarray((v * np.ones((2, N // 2))).astype(np.float32))
             for k, v in dict(thz0=300.0, qz0=0.012, qsfc=0.014, ct=0.0).items()}
    tke = cp.asarray(np.where(zm < 1500.0, 0.6, 0.01).astype(np.float32).reshape(nz, 2, N // 2))
    return fields, surface, state, tke


def _myj(cp, nz):
    from gpuwm.core.myjpbl import myj_pbl_step
    c, s, state, tke = _column(cp, nz)
    out = myj_pbl_step(c, s, state, tke, dtturbl=30.0, flqi=True)
    return {**out, **state, "tke": tke}


def _qnse(cp, nz):
    from gpuwm.core import myjpbl
    c, s, state, tke = _column(cp, nz)
    shape = c["dz"].shape
    mf_state = {"rc_mf": cp.zeros(shape, cp.float32)}
    mf_out = {n: cp.zeros(shape, cp.float32) for n in myjpbl.MFSHCONV_OUTPUTS_3D}
    diagnostics = {n: cp.zeros(shape, cp.float32) for n in myjpbl.MFSHCONV_DIAGNOSTICS_3D}
    out = myjpbl.qnse_pbl_step(c, s, state, tke, dtturbl=30.0, exch_h=cp.zeros(shape, cp.float32),
                               exch_m=cp.zeros(shape, cp.float32), mfshconv=True, mf_state=mf_state,
                               mf_outputs=mf_out, diagnostics=diagnostics)
    return {**out, **state, **mf_out, **diagnostics, "rc_mf": mf_state["rc_mf"], "tke": tke}


def _boulac(cp, nz):
    from gpuwm.core.boulac import launch_boulac
    c, s, _, tke = _column(cp, nz)
    out = launch_boulac(c, s, tke, dt=30.0, cp_air=1004.5, g=9.81)
    return {**out, "tke": tke}


def _bep(cp, names, nz):
    rng = np.random.default_rng(3)
    out = {}
    for name in names:
        a = np.zeros((nz + int(name == "sf_bep"), 2, N // 2), np.float32)
        a[:4] = rng.uniform(1e-4, 1e-3, a[:4].shape)
        if name in ("vl_bep", "sf_bep"):
            a[:] = 1.0
            a[:4] = 0.8
        if name in ("dlg_bep", "dl_u_bep"):
            a[:] = 100.0
        out[name] = cp.asarray(a)
    return out


def _myjurb(cp, nz):
    from gpuwm.core.myjurb import BEP_INPUTS, launch_myjurb
    c, s, state, tke = _column(cp, nz)
    out = launch_myjurb(c, s, state, tke, dtturbl=30.0, bep=_bep(cp, BEP_INPUTS, nz),
                        frc_urb2d=cp.full((2, N // 2), 0.6, cp.float32))
    return {**out, **state, "tke": tke}


RUNS = {"myjpbl": _myj, "qnsepbl": _qnse, "boulac": _boulac, "myjurb": _myjurb}


def _held(monkeypatch, unit, nz):
    """The frame form at any depth: what the workspace form is compared with."""
    monkeypatch.setitem(lanes.UNITS, unit, (lanes.macro(unit), nz))


def _words(result):
    return {k: v.get() for k, v in result.items() if v is not None}


@pytest.mark.parametrize("unit", sorted(RUNS))
@pytest.mark.parametrize("nz", (100, 150, 200))
def test_the_workspace_gives_the_frames_words(cp, monkeypatch, unit, nz):
    """The same column from the thread's own arrays and from the workspace.

    100 levels run in the shipped text; 150 and 200 in the same text with a
    deeper define, which this card can hold for one unit at a time.  A call
    may be cut into launches, or run in one where the card has the room.
    """
    from gpuwm.core.kernels import get_kernel_int_defines
    with monkeypatch.context() as m:
        _held(m, unit, 1024)
        if nz > 128:
            # The frame form compiled deep enough by its own define.
            real = lanes.defines
            m.setattr(lanes, "defines", lambda u, n: ((lanes.macro(u), 250),) if u == unit else real(u, n))
        frame = _words(RUNS[unit](cp, nz))
    with monkeypatch.context() as m:
        _held(m, unit, 32)
        workspace = {}
        for chunk, launches in ((128, 3), (384, 1)):
            m.setattr(lanes, "WORKSPACE_BUDGET_BYTES", chunk * lanes.stride_bytes(unit, nz))
            assert -(-N // lanes.chunk_columns(unit, nz, N)) == launches
            workspace[launches] = _words(RUNS[unit](cp, nz))
        depth = lanes.capacity(unit, nz)
        handle = get_kernel_int_defines(unit, _entry(unit), _variant(unit, depth))
        from gpuwm.core.kernels import kernel_local_size_bytes
        assert kernel_local_size_bytes(handle) <= lanes.FRAME_BYTES
    for launches, words in workspace.items():
        assert frame.keys() == words.keys()
        for name in frame:
            assert np.isfinite(frame[name]).all(), name
            assert np.array_equal(frame[name].view(np.uint32), words[name].view(np.uint32)), (name, launches)


def _entry(unit):
    return {"qnsepbl": "mfshconv_column"}.get(unit, unit + "_column")


def _variant(unit, depth):
    return ((lanes.macro(unit), depth),)
