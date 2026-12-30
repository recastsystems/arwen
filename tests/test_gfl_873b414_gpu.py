"""GPU module replay of WRF v4.8.0 GFL on 72 real columns captured from native WRF v4.8.0 strict.

The breakage it prevents: a transcription, support-header or launcher change
that moves any word of the scheme's output. The oracle
(tests/data/oracles/gfl_wrf480_strict239, PROVENANCE.txt) holds a captured
cu_grell_freitas_li call (NCAR CONUS 12 km benchmark input, step 3) for 72
columns (48 raining, 24 of them whose words move with the gamma function) and
two POST files from the referee's own objects: glibc 2.39 (the referee as
built) and the same objects linked with a correctly rounded tgammaf.

* Strict proof mode against a glibc 2.39 referee (GPUWM_WRF_EXACT=1, the
  default GPUWM_WRF_GLIBC): every word equals the referee's.
* Every other mode uses the engine's correctly rounded gamma: every word equals
  the correctly rounded referee's, and the glibc 2.39 words differ only in the
  columns where the two native POST files differ.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
ORACLE = ROOT / "tests/data/oracles/gfl_wrf480_strict239"


@pytest.mark.gpu
def test_gfl_replays_the_native_wrf480_columns_word_for_word():
    cp = pytest.importorskip("cupy")
    sys.path.insert(0, str(ROOT / "tools/gfl_873b414"))
    from replay_gfl import read_pre, read_post, LEVEL_IN, SURF_IN, SURF_INOUT, INT_INOUT, LEVEL_INOUT
    from gpuwm import wrf_exact
    from gpuwm.core import gfl_873b414 as gfl

    d, a, shape = read_pre(ORACLE / "pre.bin")
    ni, nk, nj = shape
    want_cr = read_post(ORACLE / "post_native_crgamma.bin", shape)
    want_glibc = read_post(ORACLE / "post_native_glibc239.bin", shape)
    ncol = ni

    def lev(x):
        return cp.ascontiguousarray(cp.asarray(x[0].T))

    def srf(x):
        return cp.ascontiguousarray(cp.asarray(x[0]))

    f = {n: lev(a[n]) for n in LEVEL_IN + ("rqvften", "rthften", "rthblten", "rqvblten", "rthraten",
                                          "gdc", "gdc2") + LEVEL_INOUT}
    f.update({n: srf(a[n]) for n in SURF_IN + SURF_INOUT + ("kpbl",) + INT_INOUT})
    for n, typ in (("itimestep", cp.int32), ("ichoice_deep", cp.int32), ("ishallow_g3", cp.int32),
                   ("dt", cp.float32), ("dxcell", cp.float32), ("xlv", cp.float32), ("cp", cp.float32),
                   ("g", cp.float32), ("r_v", cp.float32)):
        f[n] = cp.asarray([d[n]], dtype=typ)
    gfl.launch_columns(f, ncol=ncol, nz=d["kte"],
                       vertical=(d["kms"], d["kme"], d["kds"], d["kde"], d["kts"], d["kte"]))
    got = {n: cp.asnumpy(f[n]).T[None] for n in ("gdc", "gdc2") + LEVEL_INOUT}
    got.update({n: cp.asnumpy(f[n])[None] for n in SURF_INOUT + INT_INOUT})
    columns = json.loads((ORACLE / "columns.json").read_text())
    assert columns["columns"] == ncol
    referee_gamma = wrf_exact.ENABLED and not wrf_exact.referee_correctly_rounded_trig()
    want = want_glibc if referee_gamma else want_cr
    different = {n: int(np.count_nonzero(got[n].view(np.uint32) != want[n].view(np.uint32))) for n in got}
    assert sum(different.values()) == 0, different
    if referee_gamma:
        return
    gamma_columns = np.zeros(ncol, bool)
    for n in got:
        x, y = want_cr[n].view(np.uint32), want_glibc[n].view(np.uint32)
        gamma_columns |= (x != y).reshape(-1, ncol).any(axis=0) if x.ndim == 3 else (x != y)[0]
    for n in got:
        moved = (got[n].view(np.uint32) != want_glibc[n].view(np.uint32))
        moved = moved.reshape(-1, ncol).any(axis=0) if moved.ndim == 3 else moved[0]
        assert not (moved & ~gamma_columns).any(), n
    assert gamma_columns.sum() == columns["gamma_sensitive"]


@pytest.mark.gpu
def test_two_windows_read_their_own_forcing_while_the_card_is_busy():
    """The pack's table of source addresses reaches the kernel however late the other window's stream is.

    Kept as shared device arrays, the table was uploaded on the stream of the window that asked first; with that
    stream busy the other window launched on a table that had not arrived.
    """
    cp = pytest.importorskip("cupy")
    from gpuwm.core import gfl, gfl_873b414

    nz, ncol = 5, 300
    spin = cp.RawKernel("""extern "C" __global__ void spin(long long n, double* o) {
        double x = o[0]; for (long long i = 0; i < n; ++i) x = x * 0.999999999 + 1e-9; o[0] = x; }""", "spin")
    streams = [cp.cuda.Stream(non_blocking=True) for _ in range(2)]
    work = cp.ones(1)
    shape = (len(gfl._LEVEL_IN),) + gfl_873b414.lane_shape(ncol, nz + 1)

    def want(sources):
        store = np.zeros(shape, np.float32)
        for i, name in enumerate(gfl._LEVEL_IN):
            values = sources[name].get().reshape(-1, ncol)
            for column in range(ncol):
                store[i, column // 128, :values.shape[0], column % 128] = values[:, column]
        return store

    def pack(sources):
        store = cp.zeros(shape, cp.float32)
        gfl._pack_lanes(store, gfl._LEVEL_IN, sources, ncol=ncol, n=ncol, index=None, nz=nz)
        return store

    rng = np.random.default_rng(7)
    sets = [{name: cp.asarray(rng.random((nz, ncol), np.float32)) for name in gfl._LEVEL_IN} for _ in range(13)]
    for stream in streams:
        with stream:
            pack(sets[0])
            spin((1,), (1,), (cp.int64(1000), work))
    cp.cuda.Device().synchronize()
    got = []
    for sources in sets[1:]:
        with streams[0]:
            # What a small block of this stream holds before its new contents arrive: no address at all.
            stale = [cp.zeros(64, cp.uint64) for _ in range(8)]
            del stale
            spin((1,), (1,), (cp.int64(10_000_000), work))
            first = pack(sources)
        with streams[1]:
            second = pack(sources)
        got.append((first, second))
    for stream in streams:
        stream.synchronize()
    for sources, pair in zip(sets[1:], got):
        for store in pair:
            np.testing.assert_array_equal(store.get(), want(sources))


@pytest.mark.gpu
@pytest.mark.parametrize("some", [False, True])
def test_the_level_outputs_come_back_as_an_array_each(some):
    """Eight fields in one piece found no room among the pieces the memory pool held free, and it grew by all eight."""
    cp = pytest.importorskip("cupy")
    from gpuwm.core import gfl, gfl_873b414

    nz, ny, nx = 5, 15, 20
    ncol, first = ny * nx, len(gfl._LEVEL_IN)
    active = np.sort(np.random.default_rng(3).permutation(ncol)[:170]) if some else np.arange(ncol)
    n = len(active)
    shape = (first + len(gfl._LEVEL_OUT),) + gfl_873b414.lane_shape(n, nz + 1)
    store = np.random.default_rng(5).random(shape, np.float32)
    done = gfl._unpack_lanes(cp.asarray(store), first, gfl._LEVEL_OUT, ncol=ncol, n=n,
                             index=cp.asarray(active, cp.int64) if some else None, nz=nz, ny=ny, nx=nx)
    assert list(done) == list(gfl._LEVEL_OUT) and all(field.base is None for field in done.values())
    for f, field in enumerate(done.values(), start=first):
        want = np.zeros((nz, ncol), np.float32)
        for lane, column in enumerate(active):
            want[:, column] = store[f, lane // 128, :nz, lane % 128]
        np.testing.assert_array_equal(field.get(), want.reshape(nz, ny, nx))


@pytest.mark.gpu
def test_the_level_bounds_and_the_error_flag_are_read_after_their_fill():
    """Both are made once per card, by the window that asks first; the other window's launch waits for them.

    Without the wait the other window reads whatever the block held before, as long as the first stream is busy.
    """
    cp = pytest.importorskip("cupy")
    from gpuwm.core import gfl_873b414

    spin = cp.RawKernel("""extern "C" __global__ void spin(long long n, double* o) {
        double x = o[0]; for (long long i = 0; i < n; ++i) x = x * 0.999999999 + 1e-9; o[0] = x; }""", "spin")
    first, second = (cp.cuda.Stream(non_blocking=True) for _ in range(2))
    device, work = int(cp.cuda.Device().id), cp.ones(1)
    with first:
        spin((1,), (1,), (cp.int64(1000), work))
    vertical = (1, 51, 1, 51, 1, 50)
    makers = (gfl_873b414._vertical_words, gfl_873b414._saved_fct_error)
    for turn in range(3):
        for maker in makers:
            maker.cache_clear()
        cp.cuda.Device().synchronize()
        with first:
            stale = [cp.full(64, 0xA5A5A5A5, cp.uint32) for _ in range(8)]
            del stale
            spin((1,), (1,), (cp.int64(10_000_000), work))
            makers[0](device, vertical), makers[1](device)
        with second:
            seen = [makers[0](device, vertical).copy(), makers[1](device).copy()]
            second.synchronize()
            np.testing.assert_array_equal(seen[0].get(), np.array(vertical, np.int32))
            np.testing.assert_array_equal(seen[1].get(), np.zeros(1, np.uint32))
    first.synchronize()


@pytest.mark.gpu
@pytest.mark.parametrize("cut", ["rows", "both"])
def test_a_window_takes_the_columns_the_window_before_it_has_done(monkeypatch, cut):
    """Each window convects only in columns no earlier window has done, and still holds the words of the whole domain.

    The scheme leaves out the outer four cells of a grid with forced sides, and a window carries the settings of the
    domain. Handed on, the zeros of a window's own rim would stop the convection inside its neighbour. Every column
    that was not computed is NaN here until it has arrived.
    """
    cp = pytest.importorskip("cupy")
    sys.path.insert(0, str(ROOT / "tools/gfl_873b414"))
    from contextlib import nullcontext
    from dataclasses import replace
    from types import SimpleNamespace

    from replay_gfl import read_pre
    from gpuwm import numerics
    from gpuwm.config import RunConfig
    from gpuwm.core.gfl import _EDGE_BAND, GrellFreitasLi
    from tilestream import window_bands
    from tilestream.spec import plan_tiles

    monkeypatch.setattr(numerics, "_mode", "fast")
    monkeypatch.setattr(window_bands, "PROOF", True)
    d, a, _ = read_pre(ORACLE / "pre.bin")
    nz, ny, nx = d["kte"], 48, 72
    # The 72 columns on every row, each row turned by some, so that rain stands beside dry air everywhere.
    turn = (np.arange(nx)[None] + 7 * np.arange(ny)[:, None]) % 72
    level = {n: np.ascontiguousarray(a[n][0][:, turn]) for n in
             ("u", "v", "w", "t", "q", "rho", "p", "pi", "p8w", "dz8w", "rqvften", "rthften", "rthblten", "rqvblten",
              "rthraten")}
    plane = {n: np.ascontiguousarray(a[n][0][turn]) for n in ("ht", "xland", "hfx", "qfx", "gsw", "kpbl")}
    cfg = RunConfig(nx=nx, ny=ny, nz=nz, ztop=20000.0, run_seconds=720.0, dx=float(d["dxcell"]),
                    dy=float(d["dxcell"]), dt=float(d["dt"]), cu_physics=3, cu_gf_version="gfl_873b414", specified=True)

    def convect(rows, cols, k=None, bands=None):
        cut3 = {n: cp.asarray(v[:, rows, cols]) for n, v in level.items()}
        cut2 = {n: cp.asarray(v[rows, cols]) for n, v in plane.items()}
        mass = {n: v[:nz].copy() for n, v in cut3.items()}
        shape = mass["t"].shape
        state = SimpleNamespace(p=mass["p"], w=cut3["w"], ht=cut2["ht"], qi=cp.zeros(shape, cp.float32), use_theta_m=0,
                                elapsed_seconds=2 * cfg.dt)
        driver = SimpleNamespace(gf_rthdynten=mass["rthften"], gf_rqvdynten=mass["rqvften"],
                                 gf_rthblten=mass["rthblten"], gf_rqvblten=mass["rqvblten"],
                                 radiation_theta_forcing=lambda: mass["rthraten"])
        air = dict(u=mass["u"], v=mass["v"], temperature=mass["t"], qv=mass["q"], rho=mass["rho"], pressure=mass["p"],
                   exner=mass["pi"], p_interface=cut3["p8w"], dz=mass["dz8w"])
        scheme = GrellFreitasLi()
        scheme.bind_driver(driver)
        with nullcontext() if bands is None else bands.window(k, state):
            out = scheme(atmosphere=air, fields=cut2, state=state, cfg=replace(cfg, ny=shape[1], nx=shape[2]))
        named = {n: getattr(out, n) for n in ("rthcuten", "rqvcuten", "rqccuten", "rqicuten", "rainc")}
        return {n: cp.asnumpy(v) for n, v in {**named, **out.history_rates}.items()}

    whole = convect(slice(0, ny), slice(0, nx))
    assert (whole["rainc"] > 0).mean() > 0.2
    halo = 7
    specs = plan_tiles(nx, ny, nx if cut == "rows" else nx // 2, ny // 3, halo, False,
                       balance_edges=True, align_writeback=True)
    bands = window_bands.WindowBands(specs, {"cumulus": (None, _EDGE_BAND)})
    bands.begin()
    done = 0
    for k, s in enumerate(specs):
        got = convect(slice(s.cj0, s.cj0 + s.cny), slice(s.ci0, s.ci0 + s.cnx), k, bands)
        part = bands.groups["cumulus"]._now[1]
        done += part.width * part.height
        reach = halo - _EDGE_BAND
        y0, y1, x0, x1 = max(s.j0 - reach, 0), min(s.j1 + reach, ny), max(s.i0 - reach, 0), min(s.i1 + reach, nx)
        for name, values in got.items():
            np.testing.assert_array_equal(values[..., y0 - s.cj0:y1 - s.cj0, x0 - s.ci0:x1 - s.ci0],
                                          whole[name][..., y0:y1, x0:x1], err_msg=f"{name} in window {k}")
            assert not np.isnan(values).any(), (name, k)
    assert done < sum(s.cnx * s.cny for s in specs)
