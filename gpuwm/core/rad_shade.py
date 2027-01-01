# SPDX-License-Identifier: Apache-2.0
"""Radiation shading: anvil and terrain shadows on the surface radiation (``rad_shade = true``, off by default).

One step of the ``hrrr_next`` suite (:mod:`gpuwm.named_suite`; woof-nam runs the same module), behind RRTMG.  The heating
of the air stays RRTMG's word for word; only the surface fluxes change: direct shortwave by a factor in [0, 2.5], diffuse
shortwave in [0.2, 1], and the longwave by the sky a slope sees.  Level ground without cloud keeps its fluxes exactly.

The walk toward the sun goes over the 8 neighbours of a cell: 32 cells for terrain, ``rad_shade_anvil_hops`` + 1 for
anvils.  A tile needs that many halo cells (:func:`rad_shade_halo_reach`).  The geometry is built again whenever the
latitudes, longitudes or heights of the window differ (moving nests, tiles, restarts).
"""
from __future__ import annotations

import collections
import dataclasses
import datetime as _dt
import math
import hashlib
import threading
from pathlib import Path
from typing import Any

import numpy as np

RAD_SHADE_KERNEL_PATH = Path(__file__).resolve().parent / "kernels" / "rad_shade.cu"
RAD_SHADE_MODES = ("hybrid",)
RAD_SHADE_MAX_ANVIL_HOPS = 16
RAD_SHADE_TERRAIN_REACH = 32
RAD_SHADE_CACHE_MAX_BYTES = 64 * 1024 * 1024  # the geometry of all couplers together

_BLOCK = 128
_TRUE_STRINGS = frozenset({"true", ".true."})
_FALSE_STRINGS = frozenset({"false", ".false."})

_MOD_LOCK = threading.RLock()
# The geometry of every coupler, 64 MiB together at most
_GLOBAL_CACHE: "collections.OrderedDict[tuple[Any, ...], tuple[int, dict[str, Any]]]" = collections.OrderedDict()

#: What the scheme's unit is compiled with; its source stands alone, without the shared preamble.
KERNEL_OPTIONS = ("--std=c++17", "--use_fast_math")


def parse_bool_switch(value: Any, name: str) -> bool:
    """Unified strict boolean switch parser.

    Accepts Python ``bool``, Python ``int`` ``0``/``1``, and case-insensitive
    ``"true"``, ``"false"``, ``".true."``, ``".false."``. Refuses everything
    else by name (including ``"off"``, ``"no"``, ``"F"``, ``".F."``, ``"yes"``,
    ``"on"``, ``2``, ``-1``, floats, ``np.timedelta64``, ``np.datetime64``).
    """
    if isinstance(value, (np.timedelta64, np.datetime64)):
        raise ValueError(
            f"{name}={value!r} must be a boolean (True/False, 0/1, or true/false/.true./.false.)"
        )
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if type(value) is int or isinstance(value, (np.signedinteger, np.unsignedinteger)):
        iv = int(value)
        if iv in (0, 1):
            return bool(iv)
        raise ValueError(
            f"{name}={value!r} must be a boolean (True/False, 0/1, or true/false/.true./.false.)"
        )
    if isinstance(value, str):
        low = value.strip().lower()
        if low in _TRUE_STRINGS:
            return True
        if low in _FALSE_STRINGS:
            return False
    raise ValueError(
        f"{name}={value!r} must be a boolean (True/False, 0/1, or true/false/.true./.false.)"
    )


def validate_rad_shade_anvil_hops(value: Any, name: str = "rad_shade_anvil_hops") -> int:
    """Strict integer validator for ``rad_shade_anvil_hops`` in ``[0, 16]``."""
    if isinstance(value, (bool, np.bool_, np.timedelta64, np.datetime64)):
        raise ValueError(
            f"{name}={value!r} must be an integer in [0, {RAD_SHADE_MAX_ANVIL_HOPS}], not {type(value).__name__}"
        )
    if type(value) is int or isinstance(value, (np.signedinteger, np.unsignedinteger)):
        iv = int(value)
        if 0 <= iv <= RAD_SHADE_MAX_ANVIL_HOPS:
            return iv
        raise ValueError(f"{name}={iv} must be in [0, {RAD_SHADE_MAX_ANVIL_HOPS}]")
    raise ValueError(
        f"{name}={value!r} must be an integer in [0, {RAD_SHADE_MAX_ANVIL_HOPS}]"
    )


def validate_rad_shade_mode(value: Any, name: str = "rad_shade_mode") -> str:
    """The mode by name: ``hybrid`` acts on RRTMG's surface fluxes and is the only one offered."""
    if not isinstance(value, str):
        raise ValueError(f"{name}={value!r} must be 'hybrid'")
    mode = value.strip().lower()
    if mode == "native":
        raise ValueError(
            f"{name}='native' is refused: only 'hybrid' mode (RRTMG heating + 3D anvil/terrain surface "
            "flux coupling) is offered"
        )
    if mode not in RAD_SHADE_MODES:
        raise ValueError(f"{name}={value!r} must be one of {RAD_SHADE_MODES}")
    return mode


def validate_rad_shade_compatibility(cfg) -> tuple[bool, bool, int, str]:
    """What the stage runs with; asked by validate_run_config and by attach."""
    rad_on = parse_bool_switch(getattr(cfg, "rad_shade", False), "rad_shade")
    rad_ter = parse_bool_switch(getattr(cfg, "rad_shade_terrain", True), "rad_shade_terrain")
    rad_hops = validate_rad_shade_anvil_hops(
        getattr(cfg, "rad_shade_anvil_hops", 1), "rad_shade_anvil_hops"
    )
    rad_mode = validate_rad_shade_mode(
        getattr(cfg, "rad_shade_mode", "hybrid"), "rad_shade_mode"
    )
    if rad_on:
        ra_sw = getattr(cfg, "ra_sw_physics", -1)
        if ra_sw == -1:
            ra_sw = getattr(cfg, "ra_physics", 0)
        if int(ra_sw) != 4:
            raise ValueError(
                f"rad_shade=True requires ra_sw_physics=4 (RRTMG/RTE+RRTMGP), got {int(ra_sw)}"
            )
        if rad_ter and (
            int(getattr(cfg, "slope_rad", 0) or 0) != 0
            or int(getattr(cfg, "topo_shading", 0) or 0) != 0
        ):
            raise ValueError(
                "rad_shade=True with rad_shade_terrain=True refuses slope_rad!=0 or topo_shading!=0 "
                "(no double terrain counting)"
            )
        if rad_hops > 0 and int(getattr(cfg, "cloud_shadow_3d", 0) or 0) != 0:
            raise ValueError(
                "rad_shade=True with rad_shade_anvil_hops>0 refuses cloud_shadow_3d!=0 "
                "(no double 3D cloud-shadow counting)"
            )
        if int(getattr(cfg, "swint_opt", 0) or 0) == 2:
            raise ValueError(
                "rad_shade=True refuses swint_opt=2 (FARMS overwrites surface shortwave every step)"
            )
        if not RAD_SHADE_KERNEL_PATH.is_file():
            raise ValueError(f"rad_shade kernel missing: {RAD_SHADE_KERNEL_PATH}")
    return rad_on, rad_ter, rad_hops, rad_mode


def rad_shade_halo_reach(cfg) -> int:
    """The halo cells a tile needs so that a tiled run sees the shadows a whole one sees."""
    if not getattr(cfg, "rad_shade", False):
        return 0
    hops = int(getattr(cfg, "rad_shade_anvil_hops", 1) or 0)
    reach = (hops + 1) if hops > 0 else 0
    if bool(getattr(cfg, "rad_shade_terrain", True)):
        reach = max(reach, RAD_SHADE_TERRAIN_REACH)
    return reach


def _held_bytes() -> int:
    """What the kept geometry holds.  Summed at each question: a nest that leaves its place takes its entries away."""
    return sum(held for held, _ in _GLOBAL_CACHE.values())


def get_cache_bytes() -> int:
    """Bytes the geometry of all couplers holds."""
    with _MOD_LOCK:
        return _held_bytes()


def clear_all_caches() -> None:
    """Evict all cached geometry buffers across all RadShadeCoupler instances."""
    with _MOD_LOCK:
        _GLOBAL_CACHE.clear()


_JIT_MOD_CACHE: dict[int, Any] = {}


def _get_rad_kernel(func_name: str):
    """The kernels of ``rad_shade.cu`` for the card at hand."""
    if not RAD_SHADE_KERNEL_PATH.is_file():
        raise FileNotFoundError(f"radiation shading CUDA kernel missing: {RAD_SHADE_KERNEL_PATH}")
    import cupy as cp
    dev_id = int(cp.cuda.runtime.getDevice())
    with _MOD_LOCK:
        mod = _JIT_MOD_CACHE.get(dev_id)
        if mod is None:
            from gpuwm import nvrtc_ptx_cache as compiler
            from gpuwm.certify.kernel_manifest import record_module
            from gpuwm.kernel_compile_notice import observe_module_compile
            source = RAD_SHADE_KERNEL_PATH.read_text(encoding="utf-8")
            options = KERNEL_OPTIONS
            key = "gpuwm.core.kernels:rad_shade"
            with cp.cuda.Device(dev_id), observe_module_compile(key):
                binary, _ = compiler.compile_using_nvrtc(
                    source, options, None, "rad_shade.cu"
                )
                mod = cp.cuda.function.Module()
                mod.load(binary.encode() if isinstance(binary, str) else binary)
            record_module(key, source=source, options=options, module=None)
            _JIT_MOD_CACHE[dev_id] = mod
    return mod.get_function(func_name)


def _array_digest(cp, arr) -> str:
    """A digest of the words of an array, for the geometry's key."""
    host = cp.asnumpy(arr) if isinstance(arr, cp.ndarray) else np.asarray(arr)
    c_arr = np.ascontiguousarray(host, dtype=np.float32)
    h = hashlib.sha256()
    h.update(str(c_arr.shape).encode("ascii"))
    h.update(c_arr.tobytes())
    return h.hexdigest()


def _equation_of_time(julian: float, phase_days: float, sin_two: float) -> float:
    """Minutes, WRF's series on day ``julian`` (0.0 = 1 January 00 UTC)."""
    d = 2.0 * math.pi * (float(julian) - phase_days) / 365.0
    return 229.18 * (0.000075 + 0.001868 * math.cos(d) - 0.032077 * math.sin(d)
                     - 0.014615 * math.cos(2.0 * d) - sin_two * math.sin(2.0 * d))


def _sun_words(julian: float, xtime_min: float, start_time, elapsed_seconds: float,
               generation: str) -> tuple[float, float, float]:
    """``(julian, xtime, declination)`` that give the shading kernel the radiation's own sun.

    The kernel holds one series for the equation of time (day less 1.0,
    0.04089).  The minutes between that series and the sun of
    ``solar_generation`` go into ``xtime``; ``almanac`` takes the day and the
    declination of :func:`gpuwm.core.solar.almanac_words`, as the radiation does.
    """
    from gpuwm.core.rrtmg_legacy import radconst
    from gpuwm.core.solar import almanac_sun, almanac_words, solar_generation
    row = solar_generation(generation)
    day = float(julian)
    if generation == "almanac":
        year = (None if start_time is None else
                (start_time + _dt.timedelta(seconds=float(elapsed_seconds))).year)
        day, wanted = float(almanac_words(julian, year)[0]), almanac_sun(julian, year)[1]
    else:
        wanted = _equation_of_time(day, row["phase_days"], row["sin_two_coefficient"])
    minutes = wanted - _equation_of_time(day, 1.0, 0.04089)
    return day, float(xtime_min) + minutes, float(radconst(day)[0])


def _solar_declination(julian: float, start_time, elapsed_seconds: float, generation: str) -> float:
    """The declination of the radiation's own sun, radians."""
    return _sun_words(julian, 0.0, start_time, elapsed_seconds, generation)[2]


class RadShadeCoupler:
    """The shadows of tilted anvils and of terrain on one domain's surface radiation.

    Its neighbours, coordinates and terrain horizon are built again whenever latitude, longitude or height of the window
    differ (moving nests, tiles, restarts).
    """

    def __init__(
        self,
        *,
        start_time,
        latitude,
        longitude,
        shape: tuple[int, int],
        anvil_hops: int = 1,
        terrain: bool = True,
        mode: str = "hybrid",
    ) -> None:
        self.mode = validate_rad_shade_mode(mode)
        self.anvil_hops = validate_rad_shade_anvil_hops(anvil_hops)
        self.terrain = parse_bool_switch(terrain, "rad_shade_terrain")
        self.start_time = start_time
        self.shape = (int(shape[0]), int(shape[1]))
        # Exposed as latitude_deg/longitude_deg so that tilestream._SCHEME_GEOGRAPHY gathers a tile's.
        self.latitude_deg = None if latitude is None else np.ascontiguousarray(
            np.asarray(latitude if not hasattr(latitude, "get") else latitude.get(), dtype=np.float32).reshape(self.shape)
        )
        self.longitude_deg = None if longitude is None else np.ascontiguousarray(
            np.asarray(longitude if not hasattr(longitude, "get") else longitude.get(), dtype=np.float32).reshape(self.shape)
        )
        self._cache_sig: tuple[Any, ...] | None = None
        self._external_factors: dict[str, Any] | None = None
        self.geom_builds: int = 0
        self.call_count: int = 0

    @property
    def _cache_bytes(self) -> int:
        with _MOD_LOCK:
            if self._cache_sig is not None and self._cache_sig in _GLOBAL_CACHE:
                return int(_GLOBAL_CACHE[self._cache_sig][0])
            return 0

    def clear_cache(self) -> None:
        with _MOD_LOCK:
            if self._cache_sig is not None and self._cache_sig in _GLOBAL_CACHE:
                _GLOBAL_CACHE.pop(self._cache_sig)
            self._cache_sig = None

    def set_external_factors(
        self,
        *,
        topo_svf=None,
        topo_shadow=None,
        topo_slope_factor=None,
        anvil_extra=None,
    ) -> None:
        """Inject precomputed full-domain rotated-grid factors (woof-nam's column host)."""
        self._external_factors = {
            "topo_svf": topo_svf,
            "topo_shadow": topo_shadow,
            "topo_slope_factor": topo_slope_factor,
            "anvil_extra": anvil_extra,
        }

    def clear_external_factors(self) -> None:
        self._external_factors = None

    def _grid_blocks(self, n: int):
        return ((int(n) + _BLOCK - 1) // _BLOCK,), (_BLOCK,)

    def _ensure_geometry(self, cp, ny: int, nx: int, ht_2d, lat_deg_override=None, lon_deg_override=None):
        lat_src = lat_deg_override if lat_deg_override is not None else self.latitude_deg
        lon_src = lon_deg_override if lon_deg_override is not None else self.longitude_deg
        if lat_src is None or lon_src is None:
            raise ValueError("rad_shade=True requires domain latitude_deg and longitude_deg")
        lat_d = cp.ascontiguousarray(cp.asarray(lat_src, dtype=cp.float32).reshape(ny, nx))
        lon_d = cp.ascontiguousarray(cp.asarray(lon_src, dtype=cp.float32).reshape(ny, nx))
        ht_d = cp.ascontiguousarray(cp.asarray(ht_2d, dtype=cp.float32).reshape(ny, nx))

        dev_id = int(lat_d.device.id)
        # By content, never by an array's address: a tile's buffer keeps its address when it takes another window.
        sig = (
            dev_id,
            id(self),
            ny,
            nx,
            _array_digest(cp, lat_d),
            _array_digest(cp, lon_d),
            _array_digest(cp, ht_d) if self.terrain else "flat",
        )
        with _MOD_LOCK:
            if self._cache_sig == sig and sig in _GLOBAL_CACHE:
                _GLOBAL_CACHE.move_to_end(sig)
                return _GLOBAL_CACHE[sig][1]
            # Evict this instance's previous geometry before building new one
            if self._cache_sig is not None and self._cache_sig in _GLOBAL_CACHE:
                _GLOBAL_CACHE.pop(self._cache_sig)
                self._cache_sig = None

        n = ny * nx
        lat_rad = cp.empty(n, dtype=cp.float32)
        lon_rad = cp.empty(n, dtype=cp.float32)
        x_e = cp.empty(n, dtype=cp.float32)
        y_e = cp.empty(n, dtype=cp.float32)
        z_e = cp.empty(n, dtype=cp.float32)
        coc = cp.empty((n, 8), dtype=cp.int32)
        deg = cp.empty(n, dtype=cp.int32)

        k_build = _get_rad_kernel("rad_shade_build_rect_grid_kernel")
        k_build(
            *self._grid_blocks(n),
            (np.int32(ny), np.int32(nx), lat_d, lon_d, lat_rad, lon_rad, x_e, y_e, z_e, coc, deg),
        )

        slope_rad = cp.zeros(n, dtype=cp.float32)
        aspect_rad = cp.zeros(n, dtype=cp.float32)
        dh_de = cp.zeros(n, dtype=cp.float32)
        dh_dn = cp.zeros(n, dtype=cp.float32)
        topo_svf = cp.ones(n, dtype=cp.float32)
        ter_flat = cp.ascontiguousarray(ht_d.reshape(n), dtype=cp.float32)

        if self.terrain:
            k_tgeom = _get_rad_kernel("rad_shade_terrain_geometry_kernel")
            k_tgeom(
                *self._grid_blocks(n),
                (np.int32(n), np.int32(n), np.int32(8), np.int32(0),
                 x_e, y_e, z_e, lat_rad, lon_rad, ter_flat, coc, deg,
                 slope_rad, aspect_rad, dh_de, dh_dn, topo_svf),
            )

        # Read back last: the geometry is whole before another stream may find it.
        ceiling_m = float(cp.max(ter_flat).get()) + 10.0 if n > 0 else 10.0
        bufs = {
            "ny": ny, "nx": nx, "n": n,
            "lat_rad": lat_rad, "lon_rad": lon_rad,
            "x_e": x_e, "y_e": y_e, "z_e": z_e,
            "coc": coc, "deg": deg, "ter": ter_flat,
            "slope_rad": slope_rad, "aspect_rad": aspect_rad,
            "dh_de": dh_de, "dh_dn": dh_dn, "topo_svf": topo_svf,
            "ceiling_m": ceiling_m,
            "sun_e": cp.empty(n, dtype=cp.float32),
            "sun_n": cp.empty(n, dtype=cp.float32),
            "coszr": cp.empty(n, dtype=cp.float32),
            "topo_slope_factor": cp.ones(n, dtype=cp.float32),
            "topo_shadow": cp.ones(n, dtype=cp.float32),
            "anvil_tau": cp.zeros(n, dtype=cp.float32),
            "anvil_trans": cp.ones(n, dtype=cp.float32),
            "anvil_extra": cp.ones(n, dtype=cp.float32),
        }
        total_bytes = sum(v.nbytes for v in bufs.values() if isinstance(v, cp.ndarray))
        with _MOD_LOCK:
            if total_bytes <= RAD_SHADE_CACHE_MAX_BYTES:
                # Over the 64 MiB the geometry used longest ago goes first.
                while _GLOBAL_CACHE and _held_bytes() + total_bytes > RAD_SHADE_CACHE_MAX_BYTES:
                    _GLOBAL_CACHE.popitem(last=False)
                _GLOBAL_CACHE[sig] = (total_bytes, bufs)
                self._cache_sig = sig
        self.geom_builds += 1
        return bufs

    def compute_factors(
        self,
        *,
        ht_2d,
        z_interface,
        rho,
        qc,
        qi,
        qs,
        qg=None,
        julian: float,
        xtime_min: float,
        gmt: float,
        radt_min: float,
        declin: float,
        lat_deg=None,
        lon_deg=None,
    ) -> dict[str, Any]:
        """Compute 2D ``(topo_svf, topo_shadow, topo_slope_factor, anvil_extra)`` on GPU."""
        import cupy as cp

        ny, nx = int(ht_2d.shape[0]), int(ht_2d.shape[1])
        n = ny * nx
        bufs = self._ensure_geometry(cp, ny, nx, ht_2d, lat_deg, lon_deg)

        # 1. Solar ENU unit vector
        k_sol = _get_rad_kernel("rad_solar_enu_kernel")
        k_sol(
            *self._grid_blocks(n),
            (np.int32(n), np.float32(julian), np.float32(xtime_min),
             np.float32(gmt), np.float32(radt_min), np.float32(declin),
             bufs["lat_rad"], bufs["lon_rad"],
             bufs["sun_e"], bufs["sun_n"], bufs["coszr"]),
        )

        # 2. Dynamic 3D terrain shadows & slope factor
        if self.terrain:
            k_tsol = _get_rad_kernel("rad_shade_terrain_solar_kernel")
            k_tsol(
                *self._grid_blocks(n),
                (np.int32(n), np.int32(n), np.int32(8), np.int32(0),
                 bufs["x_e"], bufs["y_e"], bufs["z_e"],
                 bufs["lat_rad"], bufs["lon_rad"], bufs["ter"],
                 bufs["coc"], bufs["deg"], bufs["dh_de"], bufs["dh_dn"],
                 bufs["sun_e"], bufs["sun_n"], bufs["coszr"],
                 np.float32(bufs["ceiling_m"]),
                 bufs["topo_slope_factor"], bufs["topo_shadow"]),
            )
        else:
            bufs["topo_svf"].fill(cp.float32(1.0))
            bufs["topo_slope_factor"].fill(cp.float32(1.0))
            bufs["topo_shadow"].fill(cp.float32(1.0))

        # 3. Dynamic 3D tilted-anvil shadows
        # In the walk, hop 0 exits target column c without accumulating;
        # off-column neighbour accumulation starts at hop==1. Therefore rad_shade_anvil_hops=H
        # passes max_hops = H + 1 so that H neighbours toward the sun are met.
        if self.anvil_hops > 0:
            nz = int(rho.shape[0])
            z_lm = cp.ascontiguousarray(z_interface, dtype=cp.float32).reshape(nz + 1, n)
            rho_lm = cp.ascontiguousarray(rho, dtype=cp.float32).reshape(nz, n)
            qc_lm = cp.ascontiguousarray(qc, dtype=cp.float32).reshape(nz, n)
            qi_lm = cp.ascontiguousarray(qi, dtype=cp.float32).reshape(nz, n)
            qs_lm = cp.ascontiguousarray(qs, dtype=cp.float32).reshape(nz, n)
            qg_lm = None if qg is None else cp.ascontiguousarray(qg, dtype=cp.float32).reshape(nz, n)
            kernel_max_hops = self.anvil_hops + 1
            k_anv = _get_rad_kernel("rad_shade_anvil_shadows_kernel")
            k_anv(
                *self._grid_blocks(n),
                (np.int32(n), np.int32(n), np.int32(nz), np.int32(8),
                 np.int32(1), np.int32(0), np.int32(kernel_max_hops),
                 np.float32(julian), np.float32(xtime_min), np.float32(gmt),
                 np.float32(radt_min), np.float32(declin),
                 np.float32(0.0003), np.float32(2.52e-3), np.float32(0.85),
                 bufs["x_e"], bufs["y_e"], bufs["z_e"],
                 bufs["lat_rad"], bufs["lon_rad"],
                 bufs["coc"], bufs["deg"],
                 z_lm, rho_lm, qc_lm, qi_lm, qs_lm,
                 np.uint64(0) if qg_lm is None else qg_lm,
                 np.uint64(0), np.uint64(0),
                 bufs["anvil_tau"], bufs["anvil_trans"], bufs["anvil_extra"]),
            )
        else:
            bufs["anvil_tau"].fill(cp.float32(0.0))
            bufs["anvil_trans"].fill(cp.float32(1.0))
            bufs["anvil_extra"].fill(cp.float32(1.0))

        return {
            "topo_svf": bufs["topo_svf"].reshape(ny, nx),
            "topo_shadow": bufs["topo_shadow"].reshape(ny, nx),
            "topo_slope_factor": bufs["topo_slope_factor"].reshape(ny, nx),
            "anvil_extra": bufs["anvil_extra"].reshape(ny, nx),
            "anvil_trans": bufs["anvil_trans"].reshape(ny, nx),
            "anvil_tau": bufs["anvil_tau"].reshape(ny, nx),
            "sun_e": bufs["sun_e"].reshape(ny, nx),
            "sun_n": bufs["sun_n"].reshape(ny, nx),
            "coszr": bufs["coszr"].reshape(ny, nx),
        }

    def after_radiation(self, result, *, atmosphere, fields, state, cfg, itimestep: int):
        """The shadows on the surface fluxes of a ``RadiationResult``; the heating rates of the air stay as they are."""
        import cupy as cp

        ny, nx = int(state.p.shape[1]), int(state.p.shape[2])
        n = ny * nx

        # BREAKAGE PREVENTED: a tile with fewer halo cells than the walk would lose the shadows that start outside it.
        if getattr(state, "_tile_buffer", False) and self._external_factors is None:
            reach = rad_shade_halo_reach(cfg)
            tile_halo = getattr(state, "_tile_halo", None)
            if tile_halo is None:
                raise ValueError(
                    f"rad_shade tiled run refused: tile buffer is missing _tile_halo metadata "
                    f"(shadow walk requires reach >= {reach} cells)"
                )
            if int(tile_halo) < reach:
                raise ValueError(
                    f"rad_shade tiled run refused: shadow walk reach ({reach} cells) exceeds "
                    f"tile halo ({int(tile_halo)} cells); widen halo or run without tiling"
                )

        # The factors handed over serve one call, also one that fails.
        ext = self._external_factors
        try:
            if ext is not None:
                factors = ext
            else:
                from gpuwm.core.swint import calendar_scalars

                if self.start_time is None:
                    raise ValueError(
                        "rad_shade=True requires radiation_start_time (UTC simulation epoch)"
                    )
                solar_gen = str(getattr(cfg, "solar_generation", "wrf_480"))
                julian, xtime_min, gmt = calendar_scalars(
                    self.start_time,
                    float(state.elapsed_seconds),
                    generation=solar_gen,
                )
                radt_min = float(cfg.radt if getattr(cfg, "radt", 0.0) > 0.0 else getattr(cfg, "radt_minutes", 10.0))
                julian, xtime_min, declin = _sun_words(
                    float(julian), float(xtime_min), self.start_time,
                    float(state.elapsed_seconds), solar_gen)
                ht_2d = getattr(state, "ht", None)
                if ht_2d is None:
                    ht_2d = cp.zeros((ny, nx), dtype=cp.float32)
                # Graupel shades too: from the atmosphere handed over, else from the state.
                qg_arr = atmosphere.get("qg")
                if qg_arr is None:
                    qg_arr = getattr(state, "qg", None)
                factors = self.compute_factors(
                    ht_2d=ht_2d,
                    z_interface=atmosphere["z_interface"],
                    rho=atmosphere["rho"],
                    qc=atmosphere["qc"],
                    qi=atmosphere["qi"],
                    qs=atmosphere["qs"],
                    qg=qg_arr,
                    julian=float(julian),
                    xtime_min=float(xtime_min),
                    gmt=float(gmt),
                    radt_min=float(radt_min),
                    declin=float(declin),
                )
        finally:
            if ext is not None:
                self._external_factors = None

        topo_svf = cp.ascontiguousarray(factors["topo_svf"], dtype=cp.float32).reshape(n)
        topo_shadow = cp.ascontiguousarray(factors["topo_shadow"], dtype=cp.float32).reshape(n)
        topo_slope_factor = cp.ascontiguousarray(factors["topo_slope_factor"], dtype=cp.float32).reshape(n)
        anvil_extra = cp.ascontiguousarray(factors["anvil_extra"], dtype=cp.float32).reshape(n)

        albedo = cp.ascontiguousarray(fields["albedo"], dtype=cp.float32).reshape(n)
        emiss = cp.ascontiguousarray(fields.get("emiss", fields.get("sfc_emiss")), dtype=cp.float32).reshape(n)
        tsk = cp.ascontiguousarray(fields["tsk"], dtype=cp.float32).reshape(n)

        swdown_in = cp.ascontiguousarray(result.swdown, dtype=cp.float32).reshape(n)
        glw_in = cp.ascontiguousarray(result.glw, dtype=cp.float32).reshape(n)
        if result.swddir is None or result.swddif is None:
            raise ValueError(
                "rad_shade=True requires surface direct/diffuse split (SWDDIR/SWDDIF) from RRTMG"
            )
        swddir_in = cp.ascontiguousarray(result.swddir, dtype=cp.float32).reshape(n)
        swddif_in = cp.ascontiguousarray(result.swddif, dtype=cp.float32).reshape(n)
        gsw_in = None if result.gsw is None else cp.ascontiguousarray(result.gsw, dtype=cp.float32).reshape(n)

        bf = dict(result.boundary_fluxes) if result.boundary_fluxes is not None else None
        swdnb_in = None if (bf is None or "swdnb" not in bf) else cp.ascontiguousarray(bf["swdnb"], dtype=cp.float32).reshape(n)
        swupb_in = None if (bf is None or "swupb" not in bf) else cp.ascontiguousarray(bf["swupb"], dtype=cp.float32).reshape(n)
        lwdnb_in = None if (bf is None or "lwdnb" not in bf) else cp.ascontiguousarray(bf["lwdnb"], dtype=cp.float32).reshape(n)

        swddir_out = cp.empty(n, dtype=cp.float32)
        swddif_out = cp.empty(n, dtype=cp.float32)
        swdown_out = cp.empty(n, dtype=cp.float32)
        gsw_out = None if gsw_in is None else cp.empty(n, dtype=cp.float32)
        swdnb_out = None if swdnb_in is None else cp.empty(n, dtype=cp.float32)
        swupb_out = None if swupb_in is None else cp.empty(n, dtype=cp.float32)

        k_sw = _get_rad_kernel("rad_shade_hybrid_couple_sw_kernel")
        k_sw(
            *self._grid_blocks(n),
            (np.int32(n), anvil_extra, topo_shadow, topo_slope_factor, topo_svf, albedo,
             swddir_in, swddif_in, swdown_in,
             np.uint64(0) if gsw_in is None else gsw_in,
             np.uint64(0) if swdnb_in is None else swdnb_in,
             np.uint64(0) if swupb_in is None else swupb_in,
             swddir_out, swddif_out, swdown_out,
             np.uint64(0) if gsw_out is None else gsw_out,
             np.uint64(0) if swdnb_out is None else swdnb_out,
             np.uint64(0) if swupb_out is None else swupb_out),
        )

        changes: dict[str, Any] = {
            "swdown": swdown_out.reshape(ny, nx),
            "swddir": swddir_out.reshape(ny, nx),
            "swddif": swddif_out.reshape(ny, nx),
        }
        if gsw_out is not None:
            changes["gsw"] = gsw_out.reshape(ny, nx)

        # Longwave only where a longwave scheme runs.
        ra_lw = getattr(cfg, "ra_lw_physics", -1)
        if ra_lw == -1:
            ra_lw = getattr(cfg, "ra_physics", 0)
        if int(ra_lw) != 0:
            glw_out = cp.empty(n, dtype=cp.float32)
            lwdnb_out = None if lwdnb_in is None else cp.empty(n, dtype=cp.float32)
            k_lw = _get_rad_kernel("rad_shade_hybrid_couple_lw_kernel")
            k_lw(
                *self._grid_blocks(n),
                (np.int32(n), topo_svf, emiss, tsk, glw_in,
                 np.uint64(0) if lwdnb_in is None else lwdnb_in,
                 glw_out,
                 np.uint64(0) if lwdnb_out is None else lwdnb_out),
            )
            changes["glw"] = glw_out.reshape(ny, nx)
            if bf is not None and lwdnb_out is not None:
                bf["lwdnb"] = lwdnb_out.reshape(bf["lwdnb"].shape)

        if bf is not None:
            if swdnb_out is not None:
                bf["swdnb"] = swdnb_out.reshape(bf["swdnb"].shape)
            if swupb_out is not None:
                bf["swupb"] = swupb_out.reshape(bf["swupb"].shape)
            changes["boundary_fluxes"] = bf

        self.call_count += 1
        return dataclasses.replace(result, **changes)


def attach(driver, cfg, *, shape: tuple[int, int], latitude, longitude, start_time) -> None:
    """Attach :class:`RadShadeCoupler` onto ``PhysicsDriver`` during ``initialize_physics``."""
    import cupy as cp
    from gpuwm.core.topo_radiation import request_surface_diffuse

    # The same check for a caller of initialize_physics that built its configuration itself.
    rad_on, rad_ter, rad_hops, rad_mode = validate_rad_shade_compatibility(cfg)
    if not rad_on:
        return
    if latitude is None or longitude is None or start_time is None:
        raise ValueError(
            "rad_shade=True needs radiation_latitude, radiation_longitude, and radiation_start_time"
        )
    # Compiled here, so that a kernel that is missing stops the start and not the first radiation call.
    _get_rad_kernel("rad_shade_hybrid_couple_sw_kernel")
    driver.rad_shade = RadShadeCoupler(
        start_time=start_time,
        latitude=latitude,
        longitude=longitude,
        shape=shape,
        anvil_hops=rad_hops,
        terrain=rad_ter,
        mode=rad_mode,
    )
    request_surface_diffuse(driver.radiation_callable)
    for name in ("swddir", "swddif"):
        if name not in driver.fields:
            driver.fields[name] = cp.zeros(shape, dtype=cp.float32)
