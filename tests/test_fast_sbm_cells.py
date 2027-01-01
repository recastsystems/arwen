"""mp_physics = 30 in parts, one thread a cell (kernels/fast_sbm_cells.cuh): the words of the walk over whole columns."""
import re

import numpy as np
import pytest

from gpuwm.core import fast_sbm_cuda as sbm
from gpuwm.core.fast_sbm_condense import bin_numbers

NX, NY, NZ = 40, 30, 24


@pytest.fixture(autouse=True, scope="module")
def in_64_bits():
    """The words are those of the 64-bit form; test_fast_sbm_short.py holds a default run's 32-bit form to it."""
    from gpuwm import fp32
    kept = (sbm.module, sbm.fixed_numbers, sbm.short_numbers, bin_numbers)
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv(fp32.KEEP_ENV, "fast_sbm")
        for one in kept: one.cache_clear()
        yield
    for one in kept: one.cache_clear()


DIMS = (1, NX + 1, 1, NY + 1, 1, NZ + 1, 0, NX + 1, 0, NY + 1, 1, NZ + 1, 1, NX, 1, NY, 1, NZ)


def table(name, *shape):
    from gpuwm.tables import table_path
    with np.load(table_path("fast-sbm", sbm.DATA / "tables-float32.npz"), allow_pickle=False) as raw:
        return raw[name].ravel(order="K").reshape(shape)


def test_the_breakup_gains_left_out_are_zero():
    """fsbm_breakup sums k up to i + 1 (i in the last bin) for the pair i, j <= i."""
    gain = table("pkij", 18, 18, 18)      # j, i, k
    for i in range(18):
        for j in range(i + 1):
            assert not gain[j, i, i + 2:].any() and gain[j, i].min() >= 0


def test_the_mass_grids_double_so_a_quotient_with_a_known_divisor_is_exact():
    """fsbm_div asks for finite, not subnormal reciprocals; the grids stay far away from both ends."""
    for name in ("xl_mg", "xs_mg", "xh_mg"):
        x = table(name, -1)[:33].astype(np.float64)
        assert (np.diff(x) > 0).all() and x[0] > 1e-12 and x[-1] < 1e6


def test_strict_numerics_keep_the_walk_over_columns(monkeypatch):
    entries = lambda text: set(re.findall(r'^extern "C" __global__ (?:__maxnreg__\(\d+\) )?void (\w+)\(', text, re.MULTILINE))
    monkeypatch.setattr(sbm, "by_cells", lambda: False)
    strict = sbm.module_source()
    assert "fsbm_columns_f32" in entries(strict) and "FSBM_FIXED_FLAGS" not in strict and "FsbmCells" not in strict
    monkeypatch.setattr(sbm, "by_cells", lambda: True)
    parts = sbm.module_source()
    assert "fsbm_columns_f32" not in entries(parts) and {"fsbm_growth_open_f32", "fsbm_collide_f32", "fsbm_fall_f32"} <= entries(parts)
    flags = re.search(r"^#define FSBM_FIXED_FLAGS (.*)$", parts, re.MULTILINE)[1]
    assert [int(v) for v in flags.split(",")] == [sbm.corrected_flags()[name] for name in sbm.FLAG_FIELDS]
    assert "fsbm_columns_f32" in entries(sbm.module_source(oracle=True)) and "FSBM_FIXED_FLAGS" not in sbm.module_source(oracle=True)


@pytest.mark.parametrize("parts", [False, True])
def test_the_memory_plan_names_the_work_arrays_of_the_way_that_runs(monkeypatch, parts):
    from gpuwm.config import RunConfig
    from gpuwm.core import preflight
    monkeypatch.setattr(sbm, "by_cells", lambda: parts)
    slots = preflight.scratch_slot_registry(RunConfig(nx=8, ny=6, nz=8, dx=1000., dy=1000., ztop=10000., dt=1., run_seconds=10., moist=True, mp_physics=30))
    own = {"fsbm_hold": (2400,), "fsbm_stage": (384,), "fsbm_listed": (2,), "fsbm_doubt": (96,), "fsbm_sup": (768,), "fsbm_lists": (1536,), "fsbm_counts": (36,)}
    assert {name: tuple(shape) for name, shape in slots.items() if name in own} == (own if parts else {})


def storm(seed):
    """Cells of every kind side by side: warm, cold and freezing, dry and wet, families missing, bins missing.

    From seed 4 on also empty bins with a negative sign, and aerosol that ends early or has gaps.
    Seed 6: cells that freeze and melt in one step of a minute. The lower half stands hardly below the melting point in much rain, with
    about as much snow in a bin as freezes there; one level is so cold and so full of drops that they all freeze and heat it past the melting point."""
    rng = np.random.default_rng(seed)
    shape = (NX + 2, NZ + 1, NY + 2)
    f = {name: np.zeros(shape if name not in ("xland", "rainnc", "rainncv", "snownc", "snowncv", "graupelnc", "graupelncv") else (NX + 2, NY + 2),
                        np.float32, order="F") for name in sbm.STATE_FIELDS if name != "chem"}
    z = (np.arange(NZ + 1) + .5) * 500.
    p = 1e5 * np.exp(-z / 8000.)
    t = (298. - .0068 * z)[None, :, None] + rng.normal(0, 2., (NX + 2, 1, NY + 2))
    f["pii"][:] = ((p / 1e5) ** .2857)[None, :, None]
    f["th"][:] = t / f["pii"]
    f["rho"][:] = p[None, :, None] / (287. * t)
    f["dz8w"][:] = 500.
    f["p"][:] = p[None, :, None]
    es = 611.2 * np.exp(17.67 * (t - 273.15) / (t - 29.65))
    qv = .622 * es / (p[None, :, None] - es) * rng.uniform(.6, 1.06, shape)
    f["qv"][:] = qv
    f["qv_old"][:] = qv * rng.uniform(.99, 1.01, shape)
    f["th_old"][:] = f["th"] + rng.normal(0, .05, shape)
    f["w"][:] = rng.normal(0, 3., shape)
    f["u"][:] = rng.normal(0, 8., shape)
    f["v"][:] = rng.normal(0, 8., shape)
    f["xland"][:] = 1.
    chem = np.zeros(shape + (143,), np.float32, order="F")
    for first, count, top in ((1, 33, 3e-3), (34, 33, 2e-3), (67, 33, 3e-3)):
        peak = rng.uniform(0, 33, shape)[..., None]
        size = 10 ** rng.uniform(-14, np.log10(top), shape)[..., None] * (rng.random(shape) < .7)[..., None]
        bins = size * np.exp(-((np.arange(33) - peak) / rng.uniform(1., 7., shape)[..., None]) ** 2) / 6
        chem[..., first:first + count] = np.where((bins > 1e-25) & (rng.random(bins.shape) < .97), bins, 0)
    chem[..., 100:143] = rng.uniform(0, 1e8, shape + (43,))
    if seed > 3:
        kept = np.arange(43) < rng.integers(0, 60, shape)[..., None]
        chem[..., 100:143] *= kept & (rng.random(shape + (43,)) < .9)
        chem[(chem == 0) & (rng.random(chem.shape) < .3)] = -0.
    if seed == 6:
        for at, cold in ((np.s_[:, :NZ // 2], 273.15 - 10 ** rng.uniform(-5, -2, (NX + 2, NZ // 2, NY + 2))),
                         (np.s_[:, NZ // 2:NZ // 2 + 1], rng.uniform(220, 234, (NX + 2, 1, NY + 2)))):
            es = 611.2 * np.exp(17.67 * (cold - 273.15) / (cold - 29.65))
            for name in ("th", "th_old"): f[name][at] = cold / f["pii"][at]
            for name in ("qv", "qv_old"): f[name][at] = .622 * es / (f["p"][at] - es)
            chem[at][..., 1:100] = 0
            rain = rng.uniform(1e-4, 1e-3, cold.shape + (33,)) * (1 if cold.min() > 270 else 16)
            chem[at][..., 1:34] = rain
            if cold.min() > 270: chem[at][..., 47:55] = rain[..., 13:21] * 10 ** rng.uniform(-9, -6, cold.shape + (8,))
            else: chem[at][..., 34:100] = rng.uniform(1e-5, 1e-3, cold.shape + (66,))
    f["chem"] = chem
    return f


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5, 6])
def test_every_word_is_the_one_of_the_walk_over_columns(monkeypatch, seed):
    cp = pytest.importorskip("cupy")
    from gpuwm.local_gpu import no_local_gpu
    from gpuwm.numerics import is_strict
    if no_local_gpu(): pytest.skip("needs a card")
    if is_strict(): pytest.skip("strict numerics walk whole columns only")
    start, results = storm(seed), {}
    built = sbm.module.__wrapped__
    # the walk over columns; the parts with the 64-bit collisions alone; the parts with the collisions in pairs first, as a forecast runs them:
    # at its first step, and later, when many cells go to 64 bits at once by what an array says that may hold anything
    guess = np.random.default_rng(seed).integers(-3, 6, 4 * ((NX * NY * NZ + 3) // 4), dtype=np.int8)
    for way, parts, masses in (("columns", False, True), ("parts", True, True), ("pairs", True, False), ("beside", True, False)):
        monkeypatch.setattr(sbm, "by_cells", lambda parts=parts: parts)
        unit = built(cp.cuda.runtime.getDevice(), False)
        monkeypatch.setattr(sbm, "module", lambda device, oracle=False, unit=unit: unit)
        sbm.fixed_numbers.cache_clear(); bin_numbers.cache_clear()
        fields = {name: cp.array(start[name], order="F") for name in sbm.STATE_FIELDS}
        kept = {}

        def scratch(shape, name, dtype):
            kept[name] = cp.empty(shape, dtype)
            if name == "fsbm_doubt": kept[name].view(np.int8)[:] = cp.asarray(guess) if way == "beside" else 0
            return kept[name]

        stopped = None
        try: sbm.launch(5, 60. if seed == 6 else 10., 1000., 1000., DIMS, fields, scratch, masses=masses)
        except RuntimeError as error: stopped = str(error)
        results[way] = {name: cp.asnumpy(a) for name, a in fields.items()}, cp.asnumpy(kept["fsbm_tally"]), cp.asnumpy(kept["fsbm_status"]), stopped
    sbm.fixed_numbers.cache_clear(); bin_numbers.cache_clear()
    a, tally_a, status_a, stop_a = results["columns"]
    fine = status_a.reshape(NY, NX) == 0      # a column that stops leaves its fields half done, and ends the step
    print("columns that stop:", int((~fine).sum()), "work:", tally_a[:, 8:16].sum(0).astype(int).tolist())
    assert fine.mean() > .5 and (tally_a[:, 8:16].sum(0) > 0).all()
    if seed > 3:      # the collisions give an empty bin of drops back without its sign
        for v, *_ in results.values(): v["chem"][..., 1:34] += 0.
    for way in ("parts", "pairs", "beside"):
        b, tally_b, status_b, stop_b = results[way]
        assert np.array_equal(status_a, status_b) and stop_a == stop_b, way
        for name in sbm.STATE_FIELDS:
            order = {2: (1, 0), 3: (2, 0, 1), 4: (2, 0, 1, 3)}[a[name].ndim]      # the column first
            x, y = (np.ascontiguousarray(v[name].transpose(order)[1:NY + 1, 1:NX + 1][fine]).view(np.uint32) for v in (a, b))
            assert np.array_equal(x, y), (way, name)
        assert np.array_equal(tally_a[status_a == 0][:, 8:], tally_b[status_a == 0][:, 8:]), way
        if way == "parts": np.testing.assert_allclose(tally_a[status_a == 0], tally_b[status_a == 0], rtol=1e-14, atol=0)


#: The collisions of one cell in 64 bit and in pairs of 32-bit numbers, routine by routine: after each one every bin of the first has to lie
#: inside the bound of the second.  count: bins and bins outside for each routine, then cells given up; seen: distance over bound.
SIDE_BY_SIDE = r"""
__device__ bool check_bins(const fsbm_sure::Bin* b, const double* d, int stage, unsigned long long* count, int* worst) {
  bool fine = true;
  for (int k = 1; k <= 33; ++k) {
    double v = ((double)b[k].v.h + (double)b[k].v.l) * 0x1p-100, e = (double)b[k].e * 0x1p-100, q = fabs(v - d[k]);
    bool out = !(q <= e);
    atomicAdd(&count[3 * stage], 1ull);
    if (out) { atomicAdd(&count[3 * stage + 1], 1ull); fine = false; }
    float ratio = e > 0. ? (float)(q / e) : (q > 0. ? 9.e9f : 0.f);
    atomicMax(&worst[stage], __float_as_int(ratio));
  }
  if (!fine) atomicAdd(&count[3 * stage + 2], 1ull);
  return fine;
}
extern "C" __global__ void fsbm_check_f32(FSBM_CELL_ARGS, const FsbmSure* sure, unsigned long long* count_, int* worst) {
  using namespace fsbm_sure;
  typedef float R;
  FSBM_THREAD;
  if (gid >= count) return;
  const FsbmCells C(dims, tp, ikr, ap, work);
  const int c = (int)(list[gid] & ((1ull << FSBM_LIST_CELL_BITS) - 1));
  const long o = C.cell(c), sn = C.n;
  const float* bins = C.bins(o);
  const double tt = hold[2 * (long)c];
  const FsbmTab<float>& T = C.T; const FsbmFixed& X = *fixed; const FsbmSure& Y = *sure;
  const float pp_r = C.pcgs[o];
  double d1[34], d3[34], d5[34], s1 = 0.;
  Bin g1[34], g3[34], g5[34];
  bool drop = false, snow = false, hail = false, brk = false;
  for (int k = 1; k <= 33; ++k) {
    const float xl = T.xl[k-1], xs = T.xs[k-1], xh = T.xh[k-1];
    const float a = bins[(FSBM_OFF_DROP + k - 1) * sn] * 3.f * xl * xl * 1.e3f, b = bins[(FSBM_OFF_SNOW + k - 1) * sn] * 3.f * xs * xs * 1.e3f,
                h = bins[(FSBM_OFF_DENSE + k - 1) * sn] * 3.f * xh * xh * 1.e3f;
    d1[k] = a; d3[k] = b; d5[k] = h; s1 += (double)a;
    g1[k] = {{a * scale, 0.f}, 0.f}; g3[k] = {{b * scale, 0.f}, 0.f}; g5[k] = {{h * scale, 0.f}, 0.f};
    drop |= d1[k] > 1.e-16; brk |= d1[k] > 1.e-16 && k > FSBM_KRMIN_BREAKUP; snow |= d3[k] > 1.e-16; hail |= d5[k] > 1.e-16;
  }
#define CHECK_GIVE_UP(stage) { atomicAdd(&count_[60 + stage], 1ull); return; }
#define CHECK_ALL(stage) if (!(check_bins(g1, d1, stage, count_, worst) & check_bins(g3, d3, stage, count_, worst) & check_bins(g5, d5, stage, count_, worst))) return;
  const float alwc = FSBM_COL * (float)s1 * 1.e-3f * 1.e6f;
  if (drop) {
    const FsbmCkLL ck = {T.ywll, T.ecoalmassm, pp_r, dt};
    fsbm_pairs<1, false>(d1, d1, d1, ck, X.x[0], X.x[0], X.rx[0], X.rx[0], T.chucm, T.ima, 1.0, 0);
    Liquid ll = {pp_r, dt};
    if (!pairs<1,false>(g1, g1, g1, ll, Y, 0, 0, LL, one, 0)) CHECK_GIVE_UP(1)
    CHECK_ALL(1)
    fsbm_keep_mass(d1, s1);
    if (!keep(g1, from_double(s1))) CHECK_GIVE_UP(2)
    CHECK_ALL(2)
    if (brk) {
      if (fsbm_breakup_steps(d1, T, X, dt, fsbm_fixed_flags().breakup_retry_cap)) CHECK_GIVE_UP(3)
      if (!breakup(g1, T, Y, dt)) CHECK_GIVE_UP(3)
      CHECK_ALL(3)
    }
  }
  if (tt <= (double)273.15f) {
    const FsbmBand band = fsbm_ice_band(pp_r, dt);
    Ice ice = {band};
    if (drop && snow) {
      const FsbmCkIce<false> ls = {T.ywls, band}; const FsbmCkIce<true> sl = {T.ywls, band};
      fsbm_pairs<3, false>(d1, d3, d5, ls, X.x[0], X.x[1], X.rx[0], X.rx[1], T.chucm, T.ima, 1.0, 0);
      if (!pairs<3,false>(g1, g3, g5, ice, Y, 0, 1, LS, one, 0)) CHECK_GIVE_UP(4)
      CHECK_ALL(4)
      if (alwc < .5f) {
        fsbm_pairs<2, false>(d3, d1, d3, sl, X.x[1], X.x[0], X.rx[1], X.rx[0], T.chucm, T.ima, 1.0, 1);
        if (!pairs<2,false>(g3, g1, g3, ice, Y, 1, 0, SL, one, 1)) CHECK_GIVE_UP(5)
      } else {
        fsbm_pairs<3, false>(d3, d1, d5, sl, X.x[1], X.x[0], X.rx[1], X.rx[0], T.chucm, T.ima, 1.0, 1);
        if (!pairs<3,false>(g3, g1, g5, ice, Y, 1, 0, SL, one, 1)) CHECK_GIVE_UP(5)
      }
      CHECK_ALL(5)
    }
    if (drop && hail) {
      const FsbmCkIce<false> lh = {T.ywlh, band}; const FsbmCkIce<true> hl = {T.ywlh, band};
      fsbm_pairs<0, false>(d1, d5, d5, lh, X.x[0], X.x[2], X.rx[0], X.rx[2], T.chucm, T.ima, 1.0, 0);
      if (!pairs<0,false>(g1, g5, g5, ice, Y, 0, 2, LH, one, 0)) CHECK_GIVE_UP(6)
      CHECK_ALL(6)
      fsbm_pairs<2, false>(d5, d1, d5, hl, X.x[2], X.x[0], X.rx[2], X.rx[0], T.chucm, T.ima, 1.0, 1);
      if (!pairs<2,false>(g5, g1, g5, ice, Y, 2, 0, HL, one, 1)) CHECK_GIVE_UP(7)
      CHECK_ALL(7)
    }
    if (snow) {
      const FsbmCkIce<false> ss = {T.ywss, band};
      const double before = fsbm_gmass(d3, 33), pd = modkrn_case11<float>(tt);
      Bin was = mass(g3);
      fsbm_pairs<1, true>(d3, d3, d3, ss, X.x[1], X.x[1], X.rx[1], X.rx[1], T.chucm, T.ima, pd, 0);
      if (!pairs<1,true>(g3, g3, g3, ice, Y, 1, 1, SS, split(pd), 0)) CHECK_GIVE_UP(8)
      CHECK_ALL(8)
      fsbm_keep_mass(d3, before);
      if (!keep(g3, was)) CHECK_GIVE_UP(9)
      CHECK_ALL(9)
    }
  }
  atomicAdd(&count_[70], 1ull);
}
"""


@pytest.mark.parametrize("seed", [4, 5])
def test_every_bin_of_the_64_bit_collisions_lies_inside_the_bound_of_its_pair(monkeypatch, seed):
    cp = pytest.importorskip("cupy")
    from gpuwm import nvrtc_ptx_cache as compiler
    from gpuwm.local_gpu import no_local_gpu
    from gpuwm.numerics import is_strict
    if no_local_gpu(): pytest.skip("needs a card")
    if is_strict(): pytest.skip("strict numerics have no pairs")
    built, _ = compiler.compile_using_nvrtc(sbm.module_source() + SIDE_BY_SIDE, sbm.CUDA_OPTIONS, None, "fast_sbm.cu")
    program = cp.cuda.function.Module()
    program.load(built.encode() if isinstance(built, str) else built)
    seen = {}

    class Both:
        @staticmethod
        def get_function(name):
            run = program.get_function(name)
            if name != "fsbm_collide_sure_f32": return run

            def both(grid, block, args):
                count, worst = cp.zeros(80, np.uint64), cp.zeros(16, np.int32)
                *cell, sure, listed, _ = args
                program.get_function("fsbm_check_f32")(grid, block, (*cell, sure, count, worst))
                run(grid, block, args)
                seen.update(cells=int(cell[-1]), left=int(listed[0]), count=count.get().astype(np.int64), worst=worst.get().view(np.float32))
            return both

    monkeypatch.setattr(sbm, "module", lambda device, oracle=False: Both)
    sbm.fixed_numbers.cache_clear()
    fields = {name: cp.array(a, order="F") for name, a in storm(seed).items()}
    fields["chem"] += 0.      # a bin of -0 always goes to 64 bits: there would be little left to compare
    try: sbm.launch(5, 10., 1000., 1000., DIMS, fields, lambda shape, name, dtype: cp.zeros(shape, dtype), masses=False)
    except RuntimeError: pass      # a column of this artificial state may stop; its collisions are compared all the same
    sbm.fixed_numbers.cache_clear()
    count = seen["count"]
    print("cells", seen["cells"], "left to 64 bit", seen["left"], "bins", count[3:30:3].tolist(), "largest distance over bound", seen["worst"][1:10].round(3).tolist())
    assert (count[3:30:3] > 1000).all() and not count[4:30:3].any()
    assert (seen["worst"] <= 1.).all() and seen["left"] < .5 * seen["cells"]
