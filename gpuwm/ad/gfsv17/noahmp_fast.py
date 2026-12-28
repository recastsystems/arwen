# SPDX-License-Identifier: Apache-2.0
"""Fast generated Noah-MP derivatives with float32 state and tape weights.

Both products replay the recorded column in float64 accumulators. Round once
when returning a derivative to the float32 state.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from gpuwm.ad.gfsv17.noahmp import HERE, KERNEL, STEM, ForwardChanged, forward_source_matches

HEADERS = Path(__file__).resolve().parents[1] / "headers"
TAPE_BYTES_PER_NODE = 16 + 4 + 8  # edge record, store-list links, linear accumulator


@lru_cache(maxsize=None)
def _meta():
    return json.loads((HERE / f"{STEM}_ad_meta.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=None)
def _module(mode: str, options: tuple[str, ...], device: int):
    import cupy as cp
    src = (HERE / f"{STEM}_{mode}.cu").read_text(encoding="utf-8")
    with cp.cuda.Device(device):
        mod = cp.RawModule(code=src, options=options)
        mod.compile()
    return mod


class NoahmpAdFastTwin:
    """Tangent and adjoint of one generated float32 Noah-MP column trace."""

    def __init__(
        self,
        *,
        held_phase_change: bool = False,
        nthr_max: int = 28032,
        block: int = 64,
        max_nodes: int = 16_384,
        tape_mode: str = "aos",
        inline_push: bool = False,
        fast_store: bool = True,
    ):
        if not forward_source_matches():
            raise ForwardChanged("gpuwm/core/kernels/noahmp_gfs/noahmp_gfs_gen.cuh changed after generation")
        from gpuwm.core import noahmp_gfs as fwd
        fwd.derivative_options()  # refuses, by name, a process whose forecast runs another option set
        self.fwd = fwd
        self.held_phase_change = bool(held_phase_change)
        self.nthr_max = int(nthr_max)
        self.block = int(block)
        self.max_nodes = int(max_nodes)
        self.layout = json.loads((fwd.KDIR / "noahmp_gfs_layout.json").read_text(encoding="utf-8"))
        opts = [
            "-std=c++17",
            "-DAD_REAL=float",
            "-DAD_PURE_FP32=1",
            "-DNMP_LINEAR_SWEEP=1",
            "-DNMP_FP32=1",
            "-DNMP_PERSISTENT_GRID=1",
            "-diag-suppress=177,550,549",
            "--fmad=false",
            f"-I{HEADERS}",
        ]
        if tape_mode == "warp":
            opts.append("-DAD_TAPE_WARP_STRIDE")
        elif tape_mode == "soa":
            opts.append("-DAD_TAPE_SOA")
        if inline_push:
            opts.append("-DAD_INLINE_PUSH")
        else:
            opts.append("-DAD_NOINLINE_PUSH")
        if fast_store and tape_mode != "soa":
            opts.append("-DAD_FAST_STORE_TABLE=1")
        opts += [f"-DNMP_OPT_{k}={v}" for k, v in sorted(fwd.suite_options().items())]
        if self.held_phase_change:
            opts.append("-DNOAHMP_HELD_PHASE_CHANGE=1")
        self.options = tuple(opts)
        self.kmeta = next(k for k in _meta()["kernels"] if k["name"] == KERNEL)
        self.active_in = [a["name"] for a in self.kmeta["args"] if a["role"] == "in"]
        self.active_inout = [a["name"] for a in self.kmeta["args"] if a["role"] == "inout"]
        self._tabs = None
        self._tape_nodes = None
        self._tape_adj = None
        self._work = None
        self._tape_cap = 0
        self._thread_n = None
        self._overflow = None
        self._peak = None

    def tables(self):
        if self._tabs is None:
            import cupy as cp
            from gpuwm.core import noahmp_gfs_tables as _tables
            tm = json.loads((self.fwd.KDIR / "noahmp_gfs_table_map.json").read_text())
            tabs = _tables.build_tables(self.fwd.KDIR / "noahmptable.tbl", self.layout, tm)
            rec = _tables.pack_tables(_tables.land_tables(tabs, self.fwd.derivative_options()), self.layout,
                                      fp32=True)
            fp64 = _tables.fpvs_table()
            fp32 = np.zeros(1, np.dtype([("c1", np.float32), ("c2", np.float32),
                                         ("tb", np.float32, (fp64["tb"].shape[-1],))], align=True))
            fp32["c1"] = fp64["c1"].astype(np.float32)
            fp32["c2"] = fp64["c2"].astype(np.float32)
            fp32["tb"] = fp64["tb"].astype(np.float32)
            self._tabs = (cp.asarray(rec.view(np.uint8)), cp.asarray(fp32.view(np.uint8)))
        return self._tabs

    def _values_f32(self, values: dict, ncol: int) -> dict:
        import cupy as cp
        tb, fp = self.tables()
        v = {"tb": tb, "fp": fp, "errflg": cp.zeros(1, cp.int32)}
        ext = dict(self.fwd.STATE_FIELDS, albedo_direct_snow_ccpp=2, albedo_diffuse_snow_ccpp=2)
        for f in self.layout["drv_args"]:
            if f["kind"] != "array":
                continue
            nm = f["name"]
            ct = f["ctype"]
            is_real = ct in ("real_t", "double", "float")
            if nm in values:
                a = cp.asarray(values[nm])
                if is_real:
                    v[nm] = cp.ascontiguousarray(a, dtype=cp.float32)
                elif ct == "bool":
                    v[nm] = cp.ascontiguousarray(a != 0, dtype=cp.bool_)
                else:
                    v[nm] = cp.ascontiguousarray(a, dtype=cp.int32)
            elif f.get("optional") or f["intent"] == "out":
                shape = (ncol,) if f["rank"] == 1 else (ext[nm], ncol)
                v[nm] = cp.zeros(shape, cp.float32 if is_real else cp.int32)
            else:
                raise KeyError(f"noahmpdrv_run array {nm} not given")
        return v

    def _scalars_f32(self, scalars: dict, ncol: int) -> dict:
        s = {}
        scal_types = {f["name"]: f["ctype"] for f in self.layout["drv_args"] if f["kind"] == "scalar"}
        merged = dict(scalars)
        merged["im"] = ncol
        merged.setdefault("km", self.fwd.NSOIL)
        merged.setdefault("lsnowl", self.fwd.LSNOWL)
        for k, val in merged.items():
            ct = scal_types.get(k, "real_t")
            if ct == "int":
                s[k] = np.int32(val)
            elif ct == "bool":
                s[k] = np.bool_(bool(val))
            else:
                s[k] = np.float32(val)
        return s

    def _ensure_tape(self, nthr: int, max_nodes: int):
        import cupy as cp
        t_pad = ((int(nthr) + 31) // 32) * 32
        need = t_pad * int(max_nodes)
        if self._tape_nodes is None or need > self._tape_cap:
            self._tape_nodes = self._tape_adj = self._work = None
            self._tape_nodes = cp.empty(need * 16, dtype=cp.uint8)
            self._tape_adj = cp.empty(need, dtype=cp.float32)
            self._work = cp.empty(need, dtype=cp.float64)
            self._tape_cap = need
        if self._thread_n is None or self._thread_n.size < t_pad:
            self._thread_n = cp.zeros(t_pad, dtype=cp.uint32)
        if self._overflow is None:
            self._overflow = cp.zeros(1, dtype=cp.int32)
            self._peak = cp.zeros(1, dtype=cp.uint32)
        self._overflow.fill(0)
        self._peak.fill(0)
        return t_pad

    def tangent(self, values: dict, tangents: dict, scalars: dict, ncol: int):
        vals, derivatives, _ = self._product(values, tangents, scalars, ncol, tangent=True)
        return vals, derivatives

    def adjoint(self, values: dict, seeds: dict, scalars: dict, ncol: int, *, max_nodes: int | None = None):
        return self._product(values, seeds, scalars, ncol, tangent=False, max_nodes=max_nodes)

    def _product(self, values, direction, scalars, ncol, *, tangent, max_nodes=None):
        import cupy as cp
        vals = self._values_f32(values, ncol)
        sc = self._scalars_f32(scalars, ncol)
        mn = int(self.max_nodes if max_nodes is None else max_nodes)
        blk = self.block
        nthr = min(ncol, self.nthr_max)
        nthr = ((nthr + blk - 1) // blk) * blk
        grid = (max(1, nthr // blk),)
        fn = _module("ad", self.options, cp.cuda.Device().id).get_function(f"{KERNEL}_ad")

        _SENTINEL_F32 = np.uint32(0x7FC0DEAD)
        while True:
            t_pad = self._ensure_tape(nthr, mn)
            outs, derivatives = {}, {}
            args = []
            for a in self.kmeta["args"]:
                nm, role = a["name"], a["role"]
                if role in ("in", "inout"):
                    vin = vals[nm]
                    seed = direction.get(nm)
                    if tangent or role == "inout":
                        seed = (cp.zeros_like(vin) if seed is None
                                else cp.ascontiguousarray(seed, dtype=cp.float32))
                    # A single input word may be read at many different leaves.
                    # Sum all of its reverse contributions before rounding.
                    leaf = seed if tangent else cp.zeros(vin.shape, dtype=cp.float64)
                    if not tangent:
                        derivatives[nm] = leaf
                    if role == "in":
                        args += [vin, leaf]
                        continue
                    if tangent:
                        vo = vin.copy()
                        store = seed.copy()
                        derivatives[nm] = store
                    else:
                        vo = cp.full(vin.shape, _SENTINEL_F32, dtype=cp.uint32).view(cp.float32)
                        store = seed.copy() if nm in direction else seed
                    outs[nm] = vo
                    args += [vin, vo, store, leaf]
                elif role == "passive_ptr":
                    args.append(vals[nm])
                elif role == "passive_scalar":
                    args.append(sc[nm])
                else:
                    raise ValueError(f"unexpected role {role} for {nm}")
            args += [self._work, self._tape_nodes, self._tape_adj, np.uint64(t_pad), np.uint32(mn),
                     self._overflow, np.int32(3 if tangent else 0), np.uint64(0), self._peak]
            fn(grid, (blk,), tuple(args))
            if int(self._overflow.item()) == 0:
                if not tangent:
                    for nm, vo in outs.items():
                        untouched = vo.view(cp.uint32) == _SENTINEL_F32
                        outs[nm] = cp.where(untouched, vals[nm], vo)
                        if nm in direction:
                            derivatives[nm] += cp.where(untouched, cp.asarray(direction[nm], dtype=cp.float32), 0)
                self.max_nodes = mn
                info = {"peak_nodes": int(self._peak.item()), "max_nodes": mn,
                        "nthr": nthr, "tape_bytes": t_pad * mn * TAPE_BYTES_PER_NODE}
                return ({k: v.astype(cp.float64) for k, v in outs.items()},
                        {k: v.astype(cp.float32, copy=False).astype(cp.float64) for k, v in derivatives.items()}, info)
            if mn >= 1 << 20:
                raise RuntimeError(f"Noah-MP derivative tape overflow at {mn} nodes per column")
            mn = min(1 << 20, ((max(mn + 4096, (mn * 3) // 2) + 255) // 256) * 256)
