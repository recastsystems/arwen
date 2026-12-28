"""The seeded start change of branched and filler members: a smooth turning wind with temperature and vapour.

Members that start from one parent differ by this change alone.  The wind is that of one streamfunction, so it has no
divergence; temperature and vapour are smooth fields of their own, and the heights are integrated again
(:mod:`gpuwm.da.hydrostatic`), so the start stays in balance.

THE BREAKAGE THIS REPLACES (23 Dec 2026): one constant wind for the whole domain, at most 0.5 m/s.  The unchanged edges
sweep a constant wind out: of 0.50 m/s, 0.20 was left after one hour and 0.07 after two on a 300 km domain, and
0.14 after three hours on a 900 km one, so branched members became copies of each other.  Of a turning wind 94 percent was
left at 900 hPa after two hours.

Everything is computed on the card, level by level and then in slabs of rows, so a large domain asks for little memory
beyond its state, and a member that steps in tiles from main memory gets the words of the same member held whole.

The size is a stated choice, not fitted to forecast errors.
"""
from __future__ import annotations

import hashlib
import math
from types import SimpleNamespace

import numpy as np

CONTRACT = "gpuwm-ensemble-turning-wind-ic.v2"

#: Typical size (root mean square) of each wind component, m/s; :data:`gpuwm.ensemble.wofs_recipe.DEFAULT_WIND_AMPLITUDE`.
WIND_M_S = 0.5
#: Temperature and vapour grow with the wind: 0.5 K of potential temperature and 5 percent of the vapour at 1.5 m/s.
THETA_K_PER_M_S = 1.0 / 3.0
VAPOUR_FRACTION_PER_M_S = 1.0 / 30.0
#: Lengths on a domain wide enough for them; a smaller domain takes the longest wave it can hold.
WIND_LENGTH_KM, SCALAR_LENGTH_KM = 140.0, 60.0
VERTICAL_LEVELS = 3.0
#: Fewest points across for which that longest wave spans two cells.
SMALLEST_DOMAIN_POINTS = 13
#: The change grows from nothing at the edge to its size over this many rows.
RIM_ROWS = 5
#: Draws of the vapour are held within this many standard deviations.
CLIP_SIGMAS = 3.0
#: Card memory one slab of rows of the height balance is sized for.
SLAB_BYTES = 64 << 20
#: What a slab takes at its peak over that size: a domain that steps in tiles also has its rows copied in, and pressure made.
SLAB_FACTOR = 2.5

_SOURCE = r'''
extern "C" __device__ __forceinline__ unsigned long long hash_seed(unsigned long long x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
// One standard normal number of a point: the same whatever part of the domain is asked for.
extern "C" __device__ __forceinline__ float normal_at(unsigned long long key, int z, int y, int x) {
    unsigned long long h = hash_seed(key + (((unsigned long long)z << 42) | ((unsigned long long)y << 21) | (unsigned long long)x));
    float a = __fmul_rn(__fadd_rn(__uint2float_rn((unsigned int)(h >> 41)), 0.5f), 0x1p-23f);
    float b = __fmul_rn(__uint2float_rn((unsigned int)(h & 0xffffffULL)), 0x1p-23f);
    return __fmul_rn(__fsqrt_rn(__fmul_rn(-2.0f, logf(a))), cospif(b));
}
extern "C" __global__ void start_change_noise(float *out, unsigned long long key, int level, int rows, int cols,
                                              const float *w, int r) {
    long long n = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= (long long)rows * cols) return;
    int y = (int)(n / cols), x = (int)(n % cols);
    float sum = 0.0f;
    for (int m = -r; m <= r; ++m) sum = __fmaf_rn(w[m < 0 ? -m : m], normal_at(key, level + r + m, y, x), sum);
    out[n] = sum;
}
// Smooth along rows (stride 1) or columns (stride cols_in); the input is r points longer on each side.
extern "C" __global__ void start_change_smooth(const float *in, float *out, int rows, int cols, int cols_in, int stride,
                                               const float *w, int r) {
    long long n = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= (long long)rows * cols) return;
    const float *first = in + (n / cols) * cols_in + n % cols;
    float sum = 0.0f;
    for (int m = 0; m <= 2 * r; ++m) sum = __fmaf_rn(w[m < r ? r - m : m - r], first[(long long)m * stride], sum);
    out[n] = sum;
}
extern "C" __device__ __forceinline__ int rim_distance(int y, int x, int rows, int cols, int rim) {
    int d = min(min(y, rows - 1 - y), min(x, cols - 1 - x));
    return min(d, rim);
}
// wind += scale * taper * difference of the streamfunction along the other axis.
extern "C" __global__ void start_change_wind(const float *psi, int psi_cols, int step, float *wind, float *change,
                                             int rows, int cols, const float *taper, int rim, float scale) {
    long long n = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= (long long)rows * cols) return;
    int y = (int)(n / cols), x = (int)(n % cols), d = rim_distance(y, x, rows, cols, rim);
    change[n] = 0.0f;
    if (d == 0) return;
    const float *p = psi + (long long)y * psi_cols + x;
    float add = __fmul_rn(__fmul_rn(scale, taper[d]), __fsub_rn(p[step], p[0]));
    change[n] = add;
    wind[n] = __fadd_rn(wind[n], add);
}
// Dry potential temperature takes an added change, vapour a factor whose mean is 1.
extern "C" __global__ void start_change_scalars(const float *draw_t, const float *draw_q, float *thp, float *qv,
                                                const float *thb, int thb_step, float *change_t, float *change_q,
                                                int rows, int cols, const float *taper, const float *mean_log, int rim,
                                                float size_theta, float size_q, float clip, int moist_theta, double rvovrd) {
    long long n = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= (long long)rows * cols) return;
    int d = rim_distance((int)(n / cols), (int)(n % cols), rows, cols, rim);
    change_t[n] = 0.0f; change_q[n] = 0.0f;
    if (d == 0) return;
    float add = __fmul_rn(__fmul_rn(size_theta, taper[d]), draw_t[n]);
    float g = fmaxf(-clip, fminf(clip, draw_q[n]));
    float factor = expf(__fsub_rn(__fmul_rn(__fmul_rn(size_q, taper[d]), g), mean_log[d]));
    float vapour = __fmul_rn(qv[n], factor);
    change_t[n] = add; change_q[n] = __fsub_rn(factor, 1.0f);
    if (moist_theta) {
        double before = __dadd_rn(1.0, __dmul_rn(rvovrd, (double)qv[n])), after = __dadd_rn(1.0, __dmul_rn(rvovrd, (double)vapour));
        double base = (double)thb[n * thb_step], full = __dadd_rn(base, (double)thp[n]);
        thp[n] = (float)__dsub_rn(__dmul_rn(__dadd_rn(__ddiv_rn(full, before), (double)add), after), base);
    } else thp[n] = __fadd_rn(thp[n], add);
    qv[n] = vapour;
}
'''

_WINDS = ("u", "v")
#: What the change writes, and the columns the height balance and the pressure read.
WRITTEN = ("u", "v", "thp", "qv", "php", "p", "al", "alt")
COLUMNS = ("mup", "thb", "phb", "dphb_resid", "alb", "pb", "mub2d", "c1h", "c2h", "c3h", "c4h", "c1f", "c2f", "c3f", "c4f",
           "dc3f", "dc4f", "dnw", "rdnw", "rdn")


def start_change_lengths(cfg):
    """``(wind, scalar)`` lengths in km of one domain's start change."""
    dx_km, dy_km = float(cfg.dx) / 1000.0, float(cfg.dy) / 1000.0
    if min(cfg.nx, cfg.ny) < SMALLEST_DOMAIN_POINTS:
        raise ValueError(f"a domain of {cfg.nx} x {cfg.ny} points is too small for a start change; "
                         f"it needs {SMALLEST_DOMAIN_POINTS} points each way. Next: --wind-amplitude 0")
    longest = min(cfg.nx * dx_km, cfg.ny * dy_km) / (2.0 * math.pi) * 0.99
    # Wide spacing: no wave shorter than two cells.
    return tuple(max(min(length, longest), 2.0 * max(dx_km, dy_km)) for length in (WIND_LENGTH_KM, SCALAR_LENGTH_KM))


def _radius(length, spacing):
    return max(1, math.ceil(4.0 * length / spacing))


def _slab(cfg, masses):
    """``(bytes of one row of the height balance, rows a slab)``."""
    row = 8 * (cfg.nz + 1) * cfg.nx * (2 * masses + 14)
    return row, min(max(1, SLAB_BYTES // row), cfg.ny)


def start_change_peak_bytes(cfg):
    """Card memory the start change of one domain asks for beside its state: the level planes or a slab of rows, whichever
    is more, with the planes still held in the pool while the slab is worked on."""
    from gpuwm.da.hydrostatic import LOADING_MASSES
    from gpuwm.da.perturb import STREAMFUNCTION_SCALE_FACTOR
    length = STREAMFUNCTION_SCALE_FACTOR * start_change_lengths(cfg)[0]
    ry, rx = (_radius(length, float(spacing) / 1000.0) for spacing in (cfg.dy, cfg.dx))
    rows, cols = cfg.ny + 1, cfg.nx + 1
    planes = 4 * ((rows + 2 * ry + rows) * (cols + 2 * rx) + 8 * rows * cols)
    row, slab_rows = _slab(cfg, len(LOADING_MASSES))
    return planes + int(SLAB_FACTOR * row * slab_rows) + (1 << 20)


def _weights(length, spacing):
    """Weights 0..r of a Gaussian whose smoothed noise has the correlation ``exp(-d^2 / 2 length^2)``, for unit variance."""
    r = _radius(length, spacing)
    w = np.exp(-((np.arange(r + 1) * spacing / length) ** 2))
    return w / math.sqrt(w[0] ** 2 + 2.0 * float((w[1:] ** 2).sum()))


def _difference_size(w):
    """Standard deviation of the one-cell difference along an axis smoothed with the weights ``w``."""
    line = np.concatenate([[0.0], w[:0:-1], w, [0.0]])
    return math.sqrt(float((np.diff(line) ** 2).sum()))


def _draw_key(seed, name, cfg):
    """A field's own stream of numbers: another for each member, field and domain."""
    text = f"{int(seed)}|{name}|{cfg.nz}|{cfg.ny}|{cfg.nx}|{float(cfg.dx)!r}|{float(cfg.dy)!r}"
    return int.from_bytes(hashlib.sha256(text.encode("ascii")).digest()[:8], "little")


class _Draw:
    """Smooth unit fields of one shape, a level at a time."""

    def __init__(self, xp, module, rows, cols, length_km, cfg):
        host = [_weights(VERTICAL_LEVELS, 1.0), _weights(length_km, float(cfg.dy) / 1000.0), _weights(length_km, float(cfg.dx) / 1000.0)]
        self.y_difference, self.x_difference = _difference_size(host[1]), _difference_size(host[2])
        self.wz, self.wy, self.wx = (xp.asarray(w, dtype=xp.float32) for w in host)
        self.rz, self.ry, self.rx = (len(w) - 1 for w in host)
        self.rows, self.cols = rows, cols
        self.noise = module.get_function("start_change_noise")
        self.smooth = module.get_function("start_change_smooth")
        wide = cols + 2 * self.rx
        self.raw = xp.empty((rows + 2 * self.ry, wide), dtype=xp.float32)
        self.half = xp.empty((rows, wide), dtype=xp.float32)

    def level(self, key, k, out):
        raw, half, wide = self.raw, self.half, self.half.shape[1]
        _launch(self.noise, raw.size, raw, np.uint64(key), np.int32(k), np.int32(raw.shape[0]), np.int32(wide), self.wz, np.int32(self.rz))
        _launch(self.smooth, half.size, raw, half, np.int32(self.rows), np.int32(wide), np.int32(wide), np.int32(wide), self.wy,
                np.int32(self.ry))
        _launch(self.smooth, out.size, half, out, np.int32(self.rows), np.int32(self.cols), np.int32(wide), np.int32(1), self.wx,
                np.int32(self.rx))
        return out


def _launch(kernel, points, *args):
    kernel(((int(points) + 255) // 256,), (256,), args)


class _Level:
    """One level of a field on the card; a field in main memory is copied in and, on ``put``, back."""

    def __init__(self, xp, array, k):
        self.home = array[k] if isinstance(array, np.ndarray) else None
        self.array = xp.asarray(array[k])

    def put(self):
        if self.home is not None:
            self.home[...] = self.array.get()


def _change_levels(xp, module, views, cfg, seed, sizes, lengths, moist_theta):
    """Write wind, temperature and vapour, a level at a time; the size each of them got."""
    from gpuwm.core import constants as c
    from gpuwm.da.perturb import STREAMFUNCTION_SCALE_FACTOR, clipped_lognormal_log_mean
    nz, ny, nx = cfg.nz, cfg.ny, cfg.nx
    taper_host = 0.5 * (1.0 - np.cos(np.pi * np.arange(RIM_ROWS + 1) / RIM_ROWS))
    taper = xp.asarray(taper_host, dtype=xp.float32)
    mean_log = xp.asarray([clipped_lognormal_log_mean(sizes["qv"] * t, CLIP_SIGMAS) for t in taper_host], dtype=xp.float32)
    squares = {name: [] for name in ("u", "v", "theta", "qv")}
    square = lambda name, change: squares[name].append(xp.sum(xp.square(change), dtype=xp.float64))
    rim = np.int32(RIM_ROWS)

    draw = _Draw(xp, module, ny + 1, nx + 1, STREAMFUNCTION_SCALE_FACTOR * lengths[0], cfg)
    key, psi = _draw_key(seed, "psi", cfg), xp.empty((ny + 1, nx + 1), dtype=xp.float32)
    # One scale for both components keeps the wind free of divergence: u = -d(psi)/dy, v = d(psi)/dx.
    scale = sizes["wind"] / draw.y_difference
    faces = (("u", (ny, nx + 1), nx + 1, -scale), ("v", (ny + 1, nx), 1, scale * float(cfg.dy) / float(cfg.dx)))
    changes = {name: xp.empty(shape, dtype=xp.float32) for name, shape, _, _ in faces}
    wind = module.get_function("start_change_wind")
    for k in range(nz):
        draw.level(key, k, psi)
        for name, (rows, cols), step, factor in faces:
            level = _Level(xp, views[name], k)
            _launch(wind, rows * cols, psi, np.int32(nx + 1), np.int32(step), level.array, changes[name], np.int32(rows), np.int32(cols),
                    taper, rim, np.float32(factor))
            level.put()
            square(name, changes[name])
    del draw, psi, changes

    draw = _Draw(xp, module, ny, nx, lengths[1], cfg)
    draws, changes = ([xp.empty((ny, nx), dtype=xp.float32) for _ in range(2)] for _ in range(2))
    keys = [_draw_key(seed, name, cfg) for name in ("theta", "qv")]
    scalars, thb = module.get_function("start_change_scalars"), views["thb"]
    for k in range(nz):
        for one, out in zip(keys, draws):
            draw.level(one, k, out)
        levels = [_Level(xp, views[name], k) for name in ("thp", "qv")]
        base = xp.asarray(thb[k] if thb.ndim == 3 else thb[k:k + 1])
        _launch(scalars, ny * nx, *draws, *(level.array for level in levels), base, np.int32(thb.ndim == 3), *changes,
                np.int32(ny), np.int32(nx), taper, mean_log, rim, np.float32(sizes["theta"]), np.float32(sizes["qv"]),
                np.float32(CLIP_SIGMAS), np.int32(moist_theta), np.float64(c.RVOVRD))
        for name, level, change in zip(("theta", "qv"), levels, changes):
            level.put()
            square(name, change)
    points = {"u": ny * (nx + 1), "v": (ny + 1) * nx, "theta": ny * nx, "qv": ny * nx}
    return {name: math.sqrt(float(sum(row).item()) / (nz * points[name])) for name, row in squares.items()}


def _balance_columns(xp, views, before, state, cfg, moist_theta, diagnose):
    """Integrate the heights again (and, for a domain that steps in tiles, pressure and density) in slabs of rows."""
    from gpuwm.core import constants as c
    from gpuwm.da.hydrostatic import LOADING_MASSES, rebalance_columns
    nz, ny, nx = cfg.nz, cfg.ny, cfg.nx
    masses = tuple(name for name in LOADING_MASSES if name in views)
    rows, largest = _slab(cfg, len(masses))[1], 0.0
    f64 = lambda array: xp.asarray(array, dtype=xp.float64)
    for j in range(0, ny, rows):
        here = slice(j, min(j + rows, ny))
        cut = lambda array: array if array.ndim == 1 else array[..., here, :]
        slab = {name: xp.asarray(cut(view)) for name, view in views.items() if name not in _WINDS}
        old = {name: f64(xp.asarray(cut(values))) for name, values in before.items()}
        base = f64(slab["thb"])
        base = base if base.ndim == 3 else base[:, None, None]
        dry = lambda thp, qv: (base + f64(thp)) / (1.0 + c.RVOVRD * f64(qv)) - base if moist_theta else f64(thp)
        column = SimpleNamespace(**{**slab, "thp": dry(slab["thp"], slab["qv"]), "php": xp.array(slab["php"])}, p_top=state.p_top)
        start = {"thp": dry(old["thp"], old["qv"]), "p": f64(slab["p"]),
                 **{name: old["qv"] if name == "qv" else f64(slab[name]) for name in masses}}
        receipt = rebalance_columns(column, start, hypsometric_opt=int(cfg.hypsometric_opt), how="start change of a member")
        largest = max(largest, receipt["max_abs_dphp_m2s2"])
        written = {"php": column.php}
        if diagnose:
            from gpuwm.core.diagnostics import update_diagnostics
            columns = SimpleNamespace(**{name: xp.array(value, order="C") for name, value in {**slab, **written}.items()},
                                      p_top=state.p_top, use_theta_m=moist_theta,
                                      _holds_wrf_theta=getattr(state, "_holds_wrf_theta", False))
            update_diagnostics(columns, int(cfg.hypsometric_opt))
            written.update({name: getattr(columns, name) for name in ("p", "al", "alt", "p_perturbation") if name in views})
        for name, value in written.items():
            target = cut(views[name])
            target[...] = value.get() if isinstance(target, np.ndarray) else value
    return largest


def initialize_member_winds(*, state, cfg, member_indices, seeds, phase,
                            amplitude=WIND_M_S, array_module=None):
    """Give every member its own start change, on the C-grid and in balance; the outermost row stays the parent's.

    ``state`` is a domain's state, a batch of members, or the arrays of a member that steps in tiles
    (:func:`gpuwm.ensemble.tiled_start.start_columns`).
    """
    if phase != "after_physics_before_step":
        raise ValueError("the start change of a member requires initialized physics before stepping; cold-start fields must remain identical")
    roster, seed_values = tuple(member_indices), tuple(int(seed) for seed in seeds)
    if not roster or len(roster) != len(seed_values) or len(set(roster)) != len(roster):
        raise ValueError("wind initializer needs one unique member index and seed per array member")
    amplitude = float(np.float32(amplitude))
    if not math.isfinite(amplitude) or amplitude <= 0:
        raise ValueError("wind amplitude must be positive finite float32")
    members, batch = len(roster), hasattr(state, "member_view")
    if (batch and int(state.members) != members) or (not batch and members != 1):
        raise ValueError("the state does not carry the requested complete member roster")
    if getattr(state, "qv", None) is None:
        raise ValueError("the start change needs a moist state; a dry one has no vapour to change")
    lengths = start_change_lengths(cfg)
    sizes = {"wind": amplitude, "theta": THETA_K_PER_M_S * amplitude, "qv": VAPOUR_FRACTION_PER_M_S * amplitude}
    if array_module is None:
        import cupy as array_module
    xp = array_module
    from gpuwm.certify.kernel_manifest import record_module
    from gpuwm.da.hydrostatic import LOADING_MASSES
    module = xp.RawModule(code=_SOURCE, options=("--std=c++17",))
    record_module("gpuwm.ensemble.batch_perturbation:turning-wind", source=_SOURCE, options=("--std=c++17",), module=module)
    names = WRITTEN + COLUMNS + tuple(name for name in LOADING_MASSES + ("p_perturbation",)
                                      if name != "qv" and getattr(state, name, None) is not None)
    expected = {"u": (cfg.nz, cfg.ny, cfg.nx + 1), "v": (cfg.nz, cfg.ny + 1, cfg.nx),
                **{name: (cfg.nz, cfg.ny, cfg.nx) for name in ("thp", "qv")}}
    moist_theta = int(getattr(state, "use_theta_m", getattr(cfg, "use_theta_m", 0)) or 0)
    tiled = getattr(state, "tiled", False)
    rows = []
    for position, (index, seed) in enumerate(zip(roster, seed_values)):
        views = {name: state.member_view(name, position) if batch else getattr(state, name) for name in names}
        for name, shape in expected.items():
            if tuple(views[name].shape) != shape:
                raise ValueError(f"{name} does not carry the requested complete member roster")
            if views[name].dtype != np.dtype("float32") or not views[name].flags.c_contiguous:
                raise ValueError(f"{name} must be contiguous float32 C-grid storage")
        # The parent's temperature and vapour, which the balance compares with, wait in main memory.
        before = {name: np.array(views[name]) if isinstance(views[name], np.ndarray) else views[name].get() for name in ("thp", "qv")}
        given = _change_levels(xp, module, views, cfg, seed, sizes, lengths, moist_theta)
        largest = _balance_columns(xp, views, before, state, cfg, moist_theta, diagnose=tiled)
        rows.append({"member_index": index, "increment_rms": given, "largest_height_change_m2_s2": largest})
    # Pressure and density follow from the changed temperature, vapour and heights.
    if batch:
        from gpuwm.ensemble.batch_diagnostics import prepare_update_diagnostics
        prepare_update_diagnostics(state, int(cfg.hypsometric_opt))()
    elif not tiled:
        from gpuwm.core.diagnostics import update_diagnostics
        update_diagnostics(state, int(cfg.hypsometric_opt))
    xp.cuda.get_current_stream().synchronize()
    return {"contract": CONTRACT, "member_indices": list(roster),
            "seed_sha256": hashlib.sha256(np.asarray(seed_values, dtype=np.uint64).tobytes()).hexdigest(),
            "amplitude_m_s": amplitude, "phase": phase,
            "kind": "uncalibrated smooth turning wind with balanced temperature and vapour",
            "theta_k": sizes["theta"], "vapour_fraction": sizes["qv"],
            "length_km": {"u": lengths[0], "v": lengths[0], "theta": lengths[1], "qv": lengths[1]},
            "vertical_scale_levels": VERTICAL_LEVELS, "rim_width_cells": RIM_ROWS,
            "kernel_source_sha256": hashlib.sha256(_SOURCE.encode()).hexdigest(), "members": rows}
