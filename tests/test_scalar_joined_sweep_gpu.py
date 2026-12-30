"""Word comparisons and final-stage timings for mapped fifth-order scalars."""
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture(scope="module")
def engine():
    cp = pytest.importorskip("cupy")
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip("No CUDA device")
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(str(exc))

    root = Path(__file__).resolve().parents[1]
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(root))
        if importlib.util.find_spec("gpuwm.core.state") is None:
            # The kernel-only checkout supplies the preamble in the reference unit.
            from gpuwm.core import kernels
            ref = (root / "ref/unit.cu").read_text(encoding="utf-8")
            preamble = ref[:ref.index("// gpuwm/core/kernels/pd_advection.cu")]
            pd = (root / "gpuwm/core/kernels/pd_advection.cu").read_text(encoding="utf-8")
            patch.setitem(sys.modules, "gpuwm.core.state", SimpleNamespace(DTYPE=np.float32))
            patch.setitem(sys.modules, "gpuwm.core.advection",
                          SimpleNamespace(vertical_orders=lambda cfg: (5,), WENO_SCALAR_TIER=()))
            patch.setattr(kernels, "module_source", lambda name: preamble + pd, raising=False)
            patch.setattr(kernels, "_load_module_preserving_subnormals",
                          lambda name, code, opts: cp.RawModule(code=code, options=opts), raising=False)
        else:
            from gpuwm.core import advection
            patch.setattr(advection, "vertical_orders", lambda cfg: (5,))
        from gpuwm.core import scalar_pack as sp
        patch.setattr(sp, "_species", lambda state, cfg: state.species)
        patch.setattr(sp, "_lateral", lambda state, *args: state.lateral)
        patch.setattr(sp, "_UNITS", {})
        patch.setattr(sp, "_JOINED_SWEEP", sp._JOINED_SWEEP)
        yield cp, sp


class Stage:
    has_msf = True

    def __init__(self, engine, shape, count, zone, case):
        self.cp, self.sp = engine
        cp = self.cp
        nz, ny, nx = shape
        self.cfg = SimpleNamespace(dx=1200., dy=950., spec_zone=zone, mp_physics=8)
        self.room = {}
        self.p = SimpleNamespace(shape=shape)
        self.species = []
        self.initial = {}
        self.fixed = {}
        self.physics = {}
        self.lateral = ({}, (0, 0), ())
        rng = np.random.default_rng(1049 + nz + count)

        def uniform(size, lo, hi):
            return rng.random(size, dtype=np.float32) * (hi-lo) + lo

        def smooth(a):
            for axis in range(3):
                a = (np.roll(a, 1, axis) + 2*a + np.roll(a, -1, axis)) * 0.25
            return a

        mu = uniform((ny, nx), 72000., 97000.)
        old = mu + uniform((ny, nx), -30., 30.)
        msf = uniform((ny, nx), 0.82, 1.23)
        c1 = uniform(nz, 0.5, 1.)
        c2 = uniform(nz, 100., 24000.)
        rk = uniform(nz, -95., -25.)
        fnm = uniform(nz, 0.3, 0.7)
        dt = np.float32(6.)
        ru = uniform((nz, ny, nx+1), -1.8e6, 1.8e6)
        rv = uniform((nz, ny+1, nx), -1.6e6, 1.6e6)
        ww = uniform((nz+1, ny, nx), -31., 31.)
        if case in ("courant", "islands", "unclamped"):
            cr = uniform((nz-1, ny, nx), -3.9, 3.9)
            cr[:, 2, 2:10] = [-3.9, -3., -2., -1., 1., 2., 3., 3.9]
            layer = c1[1:, None, None] * mu + c2[1:, None, None]
            ww[1:nz] = cr * layer * (2 / (rk[1:] + rk[:-1]))[:, None, None] / dt
        if case in ("special", "empty_special"):
            for j, value in enumerate((np.nan, np.inf, -np.inf), 3):
                ru[1, j, 4] = rv[2, j+4, 7] = ww[nz-2, j, 14] = value
                mu[j, 19] = old[j+3, 23] = msf[j+6, 27] = value
            mu[15, 6] = 0.
            c2[2] = 0.
        self.ru, self.rv, self.ww, self.old, self.mu = map(cp.asarray, (ru, rv, ww, old, mu))
        self.msft, self.c1h, self.c2h, self.rdnw = map(cp.asarray, (msf, c1, c2, rk))
        self.fnm, self.fnp = cp.asarray(fnm), cp.asarray(1 - fnm)
        self.dt = dt
        for n in range(count):
            name = f"q{n:02d}"
            self.species.append((name, case != "unclamped" or n != 0, 1))
            if case in ("islands", "empty_special", "sparse"):
                q = np.zeros(shape, np.float32)
                q0 = np.zeros_like(q)
                if case == "islands":
                    k = (nz-3, nz//2, 2)[n % 3]
                    for y, x in ((12, 28), (13, 29), (7, 31), (8, 32), (6, 30)):
                        q[k, y, x] = n + 1
                        q0[k, y+1, x-1] = n + 0.5
                    q[0, -2, -2] = -0.
                    source = np.zeros_like(q)
                    source[1, 2, -3] = 3.
                    self.fixed[name] = cp.asarray(source)
                elif case == "sparse":
                    box = np.s_[10+n:26+n, 80:155, 120:215]
                    q[box] = uniform(q[box].shape, 0., 0.01)
                    q0[box] = q[box]
            elif case == "constant":
                q = np.full(shape, (n+1)*0.001, np.float32)
                q0 = q.copy()
            else:
                q = uniform(shape, 0., 0.01)
                q0 = uniform(shape, 0., 0.01)
                if case == "smooth":
                    q = smooth(q)
                    q0 = q + smooth((q0 - q) * 0.1)
                elif case in ("signed", "unclamped"):
                    q -= 0.004
                    q0 -= 0.004
                    q.view(np.uint32)[:, ::3, ::3] = 0x80000001
                    q0.view(np.uint32)[::2, :, ::2] = 0x007fffff
                elif case == "special":
                    q[1, 3, 9:12] = [np.nan, np.inf, -np.inf]
                    q0[-2, 4, 9:12] = [-np.inf, np.nan, np.inf]
                elif case == "sources":
                    self.fixed[name] = cp.asarray(uniform(shape, -2., 2.))
                    self.physics[name] = cp.asarray(uniform(shape, -3., 3.))
                    frame = 2*zone*(nx+ny-2*zone)
                    self.lateral[0][name] = cp.asarray(uniform((nz, frame), -1., 1.))
                    self.lateral = (self.lateral[0], (zone, frame), tuple(self.lateral[0]))
            self.initial[name] = cp.asarray(q)
            setattr(self, name, cp.empty_like(self.initial[name]))
            setattr(self, name + "0", cp.asarray(q0))

    def scratch(self, shape, name):
        if name not in self.room:
            self.room[name] = self.cp.empty(shape, dtype=np.float32)
        return self.room[name]

    def reset(self):
        for name, q in self.initial.items():
            getattr(self, name)[...] = q

    def run(self, joined):
        self.sp._JOINED_SWEEP = joined
        physics = SimpleNamespace(scalar_for=self.physics.get) if self.physics else None
        self.sp.advance(self, self.cfg, self.ru, self.rv, self.ww, self.old, self.mu, self.dt,
                        final=True, first=False, physics_tendencies=physics,
                        fixed_tendencies=self.fixed, export=False, ordered=False)

    def words(self):
        return [getattr(self, name).get().view(np.uint32) for name in self.initial]

    def compare(self, expected, case):
        for n, (actual, wanted) in enumerate(zip(self.words(), expected)):
            bad = actual != wanted
            if bad.any():
                at = tuple(map(int, np.unravel_index(bad.argmax(), bad.shape)))
                pytest.fail(f"{case} {bad.shape}, zone {self.cfg.spec_zone}, species {n}, "
                            f"{bad.sum()} mismatches, first at {at}, "
                            f"old 0x{wanted[at]:08x}, new 0x{actual[at]:08x}")


_CASES = ("smooth", "courant", "islands", "constant", "signed", "special",
          "empty_special", "unclamped", "sources")
_SIZES = ((58, 39), (62, 35), (64, 40), (65, 58), (63, 62), (56, 64))


@pytest.mark.parametrize("count", [1, 2, 3])
@pytest.mark.parametrize("index", range(18))
def test_joined_words(engine, monkeypatch, count, index):
    _, sp = engine
    nx, ny = _SIZES[index // 3]
    delta = index % 3 - 1
    nz = (5, 49, 50, 64, 80)[(index+count) % 5]
    case = _CASES[index % len(_CASES)]
    stage = Stage(engine, (nz, ny+delta, nx+delta), count, 1 + index % 2, case)
    calls = []
    kernel = sp._kernel

    def record(name, *args, **kwargs):
        calls.append(name)
        return kernel(name, *args, **kwargs)

    monkeypatch.setattr(sp, "_kernel", record)
    stage.reset()
    stage.run(False)
    expected = stage.words()
    assert calls == ["scalar_pack_fold", "scalar_pack_scale", "scalar_pack_apply", "scalar_pack_copy"]
    calls.clear()
    stage.reset()
    stage.run(True)
    prefix = "scalar_pack_" if case == "unclamped" else "scalar_pack_joined_"
    assert calls == [prefix + "fold", "scalar_pack_joined_sweep", prefix + "copy"]
    stage.compare(expected, case)


def test_joined_sparse_blocks(engine):
    _, sp = engine
    nz, ny, nx = 80, 83, 145
    stage = Stage(engine, (nz, ny, nx), 6, 2, "islands")
    # These faces have zero scalar inputs and finite masses.
    stage.ww[35, 39, 132] = np.nan
    stage.ru[15, 66, 8] = np.inf
    stage.rv[42, 27, 96] = -np.inf
    stage.reset()
    stage.run(False)
    expected = stage.words()
    for slot in stage.room.values():
        slot.fill(np.nan)
    stage.reset()
    stage.run(True)
    stage.compare(expected, "islands")

    for name, wanted in zip(sp.WORK, expected[-3:]):
        np.testing.assert_array_equal(stage.room[name].get().view(np.uint32), wanted)

    # The high island starts above level 64. A distant tile is empty.
    flags = stage.room[sp.WORK[2*sp.LIMITER_MAX]].ravel()
    offset = ((nx+31)//32) * ((ny+7)//8) * nz
    tiles = ((ny+12)//13, 3, (nx+28)//29)
    spans = flags[offset:offset+np.prod(tiles)].get().view(np.uint32).reshape(tiles)
    assert spans[0, 0, 0] == (((nz-7) << 16) | nz)
    assert np.all(spans[4, :, 2] == 0)


def test_joined_timing(engine):
    cp, _ = engine
    results = []
    for case in ("dense", "sparse"):
        stage = Stage(engine, (49, 369, 450), 3, 1, case)
        times = []
        for joined in (False, True):
            start, stop = cp.cuda.Event(), cp.cuda.Event()
            samples = []
            for rep in range(13):
                stage.reset()
                start.record()
                stage.run(joined)
                stop.record()
                stop.synchronize()
                if rep >= 3:
                    samples.append(cp.cuda.get_elapsed_time(start, stop))
            times.append(np.median(samples))
            if joined:
                stage.compare(expected, case)
            else:
                expected = stage.words()
        results.append(f"{case} old {times[0]:.3f} ms new {times[1]:.3f} ms")
    print("49 x 369 x 450, three species, " + ", ".join(results))
