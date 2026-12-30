# SPDX-License-Identifier: Apache-2.0
"""``trace_cut``: what ``gpuwm sensitivity`` foretells for a storm against ordinary forecasts of the same storm.

Breakage this prevents: the default derivative (up to 3.1.3 ``--trace-ice 1e-6``) foretold more than a hundred times the
forecast's change of a storm's updraught after ten minutes, with every transpose test passing.  A transpose test compares the
derivative with itself; only the forecast can say that it is wrong, so here the plain engine runs from changed starts.
Also: a cut that touches the forecast, or a gradient that depends on how many states are stored.
"""
import subprocess
import sys
import textwrap

from conftest import requires_gpu

STORM = """
    import sys, numpy as np, cupy as cp
    from gpuwm.ad.regional import cases as C
    from gpuwm.core import dycore
    N, SIZE, PAIRS = 40, 0.1, 8
    if ATTACH:
        from gpuwm.ad import regional
        from gpuwm.ad.regional import options, session
        regional.attach()
    st, cfg = C.build_case("storm32", spinup=100)              # a young storm, updraught 30 m/s ten minutes later
    slot = C.StateCheckpointSlot(host=True)
    slot.save(st)
    BOX = (slice(8, 16), slice(12, 21), slice(15, 24))         # the updraught at the window's end, about 2 to 6 km up
    def restored():
        assert slot.restore_into(st)
        return st
    def changes():
        \"\"\"PAIRS smooth changes of wind (0.1 m/s), temperature (0.05 K) and vapour (0.5 %) together, 0 at the edge.\"\"\"
        rng = np.random.default_rng(5)
        def smooth(shape):                                      # waves of 6 to 30 cells and 4 to 20 levels
            z, y, x = (np.arange(n) for n in shape)
            a = sum(np.cos(2 * np.pi * z / p + a0)[:, None, None] * np.cos(2 * np.pi * y / q + b0)[None, :, None]
                    * np.cos(2 * np.pi * x / r + c0)[None, None, :]
                    for p, q, r, a0, b0, c0 in zip(rng.uniform(4, 20, 8), rng.uniform(6, 30, 8), rng.uniform(6, 30, 8),
                                                   *rng.uniform(0, 6.28, (3, 8))))
            t = [np.clip((np.minimum(np.arange(n), n - 1 - np.arange(n)) - 5) / 4.0, 0, 1) for n in shape[1:]]
            return a / a.std() * t[0][None, :, None] * t[1][None, None, :]
        qv = restored().qv.get().astype(np.float64)
        for _ in range(PAIRS):
            yield {f: SIZE * s * smooth(getattr(st, f).shape) * (qv if f == "qv" else 1.0)
                   for f, s in (("u", 1.0), ("v", 1.0), ("thp", 0.5), ("qv", 0.05))}
"""


def _run(code, attach=True, args=()):
    text = f"ATTACH = {attach}\n" + textwrap.dedent(STORM) + textwrap.dedent(code)
    proc = subprocess.run([sys.executable, "-c", text, *map(str, args)], capture_output=True, text=True, timeout=1800)
    assert proc.returncode == 0, proc.stdout[-4000:] + proc.stderr[-4000:]
    return proc.stdout


@requires_gpu
def test_the_default_foretells_what_the_forecast_does_after_ten_minutes_of_a_storm(tmp_path):
    import cupy  # noqa: F401
    made = tmp_path / "made.npy"
    _run("""
        made = []
        for d in changes():
            J = []
            for sign in (1.0, -1.0):
                restored()
                for f, x in d.items():
                    a = getattr(st, f)
                    a[...] = cp.asarray(a.get() + sign * x, dtype=a.dtype)
                for _ in range(N):
                    dycore.step(st, cfg)
                J.append(float(cp.maximum(st.w[BOX], 0).astype(cp.float64).__pow__(8).sum() ** 0.125))
            made.append(0.5 * (J[0] - J[1]))
        np.save(sys.argv[1], made)
    """, attach=False, args=[made])
    print(_run("""
        reg = options.sensitivity_default(None, cfg)
        assert reg.trace_cut == 1e-6 and reg.trace_ice == 0.0
        def seeds(state):
            w = cp.maximum(state.w[BOX], 0).astype(cp.float64)
            g = cp.zeros(state.w.shape, cp.float64)
            g[BOX] = w ** 7 * (w ** 8).sum() ** (0.125 - 1.0)
            return [(state.w, g)]
        g = {f: v.get() for f, v in session.Adjoint(restored(), cfg, regularisation=reg, checkpoints="host")
             .gradient(N, seeds, slots=N).items() if f in ("u", "v", "thp", "qv")}
        told, made = np.array([sum(float((g[f] * d[f]).sum()) for f in d) for d in changes()]), np.load(sys.argv[1])
        r, slope = np.corrcoef(told, made)[0, 1], (told * made).sum() / (told * told).sum()
        print("foretold", np.round(told, 3), "made", np.round(made, 3), "r %.3f slope %.3f" % (r, slope))
        assert r > 0.98 and 0.85 < slope < 1.15, (r, slope)
    """, args=[made]))


@requires_gpu
def test_the_cut_leaves_the_forecast_alone_and_does_not_depend_on_the_stored_states():
    import cupy  # noqa: F401
    _run("""
        N = 4
        def seeds(state):
            return [(state.w, cp.ones(state.w.shape, cp.float64))]
        restored()
        for _ in range(N):
            dycore.step(st, cfg)
        end = {f: session.get_field(st, f).get().tobytes() for f in session.state_fields(st)}
        got = []
        for slots in (None, 2):
            adj = session.Adjoint(restored(), cfg, regularisation=options.Regularisation(trace_cut=1e-6), checkpoints="host")
            got.append({f: v.get() for f, v in adj.gradient(N, seeds, slots=slots).items()})
            assert {f: session.get_field(adj.state, f).get().tobytes() for f in end} == end, slots
            st = adj.state
        assert all(got[0][f].tobytes() == got[1][f].tobytes() for f in got[0])
        restored()
        for f, mass in (("qc", "qc"), ("qr", "qr"), ("qi", "qi"), ("qs", "qs"), ("qg", "qg"), ("ni", "qi"), ("nr", "qr")):
            thin = getattr(st, mass).get() < np.float32(1e-6)
            assert thin.any() and not got[0][f][thin].any(), f
        assert got[0]["qr"].any() and got[0]["qv"].any()
    """)
