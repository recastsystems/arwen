"""The spectral bins' transport after the three stages, a group of bins at a time (mp_physics = 30).

Nothing inside the three stages reads the 142 bins: the pressure, the density and the winds take the bulk masses. So
the bins need not move beside the other scalars. Each stage leaves its mass fluxes and its column mass here, and behind
the last one a few bins at a time are mixed and taken through the same three updates, with the same roundings in the same
order. A step then holds three buffers of one group instead of a time-t copy and a mixing rate of every bin.

In a group four bins lie side by side (kernels/fast_sbm_transport.cu). What the group cannot take (:func:`fast_sbm_groups.planned`,
:func:`begin`) goes the way of the other scalars, with its copies made then.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from gpuwm.core import fast_sbm_groups as groups
from gpuwm.core.fast_sbm_contract import BIN_SPECIES
from gpuwm.core.fast_sbm_groups import LAST_ROWS, LEAD, ROWS, SIDE, WALK_LEVELS, WALK_ROWS

_BINS = frozenset(BIN_SPECIES)
_UNITS: dict = {}


def save(state) -> None:
    """The time-t copies after all, for a step that takes the bins along with the other scalars."""
    import cupy as cp
    if getattr(state, BIN_SPECIES[0] + "0", None) is None:
        room = cp.empty_like(state.fast_sbm_bins)
        for index, name in enumerate(BIN_SPECIES):
            setattr(state, name + "0", room[index])
    for name in BIN_SPECIES:
        getattr(state, name + "0")[...] = getattr(state, name)


def begin(state, cfg, rates, *, plain: bool):
    """This step's :class:`Step`, or None when the bins go with the other scalars. ``plain``: nothing watches or
    captures the stages. ``rates`` are the physics tendencies."""
    import cupy as cp
    from gpuwm.core import ad_seams, dycore, launch_observer, scalar_pack
    from gpuwm.core.state import DomainState
    from gpuwm.ingest import lateral_bc
    nz, ny, nx = state.p.shape
    bins = state.fast_sbm_bins
    if (not plain or not groups.planned(cfg) or type(state) is not DomainState or not state.has_msf
            or ad_seams.HANDLER is not None or launch_observer.OBSERVER is not None
            or dycore._stage_exchange_after(0) or dycore._stage_exchange_after(1)
            or not isinstance(bins, cp.ndarray) or bins.dtype != np.float32 or not bins.flags.c_contiguous
            or bins.shape != (len(BIN_SPECIES), nz, ny, nx) or (nz + 1) * (ny + 9) * (nx + 48) >= 2**31
            or (cfg.diff_opt == 1 and cfg.diff_6th_opt > 0 and not dycore._filter_mass(state, cfg))
            or min(ny, nx) <= 2 * cfg.spec_zone or not scalar_pack.holds(state, cfg)
            or any(getattr(state, name).data.ptr != bins.data.ptr + index * state.p.nbytes
                   for index, name in enumerate(BIN_SPECIES))):
        return None
    if rates is not None and any(rates.scalar_for(name) is not None for name in BIN_SPECIES):
        return None
    if state.lateral_boundaries is not None:
        # The interval's names only: its tables are evaluated once a step, at the first tendency.
        interval = lateral_bc._served_external_interval(state, state._lateral_boundary_device)[0]
        if not _BINS.isdisjoint(interval.fields):
            return None
    return Step(state, cfg)


class Step:
    """One step's bins: :meth:`keep` a stage's fluxes, then :meth:`finish`."""

    def __init__(self, state, cfg):
        from gpuwm.core.fast_sbm_room import Loan
        self.state, self.cfg, self.stages, self.mixing = state, cfg, [], None
        self.scratch = self.loan = Loan(state, cfg, "fast_sbm_transport", groups.loan_bytes(cfg))
        self.bins = groups.widest(cfg, self.loan.capacity())

    def close(self) -> None:
        self.loan.close()

    def keep(self, ru, rv, ww, dt, implicit=None) -> None:
        """A stage's mass fluxes, its new column mass and its length. The last stage's fluxes are read where they are."""
        state, stage = self.state, len(self.stages) + 1
        if implicit is not None:
            ww = implicit[0]
        if stage < 3:
            kept = [self.scratch(a.shape, f"sbm_group_{name}_{stage}") for name, a in (("ru", ru), ("rv", rv), ("ww", ww))]
            for there, here in zip(kept, (ru, rv, ww)):
                there[...] = here
            ru, rv, ww = kept
        self.stages.append((ru, rv, ww, state.mub2d + state.mup, np.float32(dt), implicit))

    def finish(self) -> None:
        """Mix the bins and take them through the three stages, a group at a time."""
        from gpuwm.core import ieva
        from gpuwm.core.advection import vertical_orders
        from gpuwm.ingest import lateral_bc
        state, cfg = self.state, self.cfg
        if self.mixing is None or len(self.stages) != 3:
            raise RuntimeError("the spectral bins' transport is missing its mixing metrics or a stage")
        shape = nz, ny, nx = state.p.shape
        value, rate, after = self.scratch(groups.buffers_shape(shape, self.bins), groups.BUFFERS)
        box = np.array([nz, ny, nx, value.shape[2], value.shape[3] // SIDE, ROWS, LEAD], np.int32)
        box = np.frombuffer(box.tobytes(), np.dtype(("V", box.nbytes)))
        blocks = groups.blocks(shape)
        marks = self.scratch(groups.marks_shape(shape, self.bins), groups.MARKS).view(np.uint64)
        marks.fill(0)
        blocks = np.frombuffer(np.array(blocks, np.int32).tobytes(), np.dtype(("V", 12)))
        order = vertical_orders(cfg)[0]
        stages, last = _unit(order, False), _unit(order, True)
        i32, f32 = np.int32, np.float32
        width, dx_inv, dy_inv = i32(cfg.spec_zone), f32(1.0 / cfg.dx), f32(1.0 / cfg.dy)
        frame = lateral_bc._perimeter_count(ny, nx, cfg.spec_zone)
        mass = state.mub2d + state.mup0
        levels = (state.rdnw, state.fnm, state.fnp, state.c1h, state.c2h)
        (ru1, rv1, ww1, mu1, dt1, _), (ru2, rv2, ww2, mu2, dt2, _), (ru3, rv3, ww3, mu3, dt3, implicit) = self.stages
        tiles = ((nx + 31) // 32, (ny + 7) // 8)
        rows = -(-ny // (LAST_ROWS - 2))
        bins = state.fast_sbm_bins

        def stage(name, stencil, out, ru, rv, ww, mu, dt, packs, seen, own, made, before=None):
            stages.get_function(name)((tiles[0] * packs, -(-ny // WALK_ROWS), -(-nz // WALK_LEVELS)), (32, WALK_ROWS, 1), (
                stencil, value, rate, out, ru, rv, ww, *levels, mass, mu, state.msft, dx_inv, dy_inv, dt, dt3, width, box,
                seen, own, made, before, blocks))
            stages.get_function("bins_flow_ring")(((nz * frame + 255) // 256, packs), (256,), (
                out, ru, rv, width, i32(frame), box, made, blocks))

        for turn, first in enumerate(range(0, len(BIN_SPECIES), self.bins)):
            mixed, once, twice = marks[:, turn]
            # What the group before left in the buffers: elsewhere they hold zeros. The first finds them as another part of the step left them.
            was_mixed, was_once, was_twice = marks[:, turn - 1] if turn else (None, None, None)
            part = bins[first:first + self.bins]
            packs = -(-len(part) // SIDE)
            spare = after.ravel()[:part.size].reshape(part.shape)
            if not self.mixing(first, part, spare, value, rate, box, mixed, was_twice, was_mixed, blocks):
                was_once = None          # the rates came through this buffer
                for plain, out, mask, before in ((part, value, 0xffffffff, was_twice), (spare, rate, 0x7fffffff, was_mixed)):
                    stages.get_function("bins_gather")((*tiles, nz * packs), (32, 8, 1), (
                        plain, out, i32(len(part)), box, mixed, before, blocks, np.uint32(mask)))
            stage("bins_first_stage", value, after, ru1, rv1, ww1, mu1, dt1, packs, mixed, mixed, once, was_once)
            stage("bins_second_stage", after, value, ru2, rv2, ww2, mu2, dt2, packs, once, mixed, twice)
            last.get_function("bins_last_stage")(((nx + 28) // 29 * -(-len(part) // 2), rows, 1), (32, LAST_ROWS, 1), (
                value, rate, part, ru3, rv3, ww3, *levels, mass, mu3, state.msft, f32(cfg.dx), f32(cfg.dy),
                dx_inv, dy_inv, dt3, width, box, twice, mixed, blocks))
            if implicit is None:
                stages.get_function("bins_outer_ring")(((-(-nz // WALK_LEVELS) * frame + 255) // 256, packs), (256,), (
                    part, ru3, rv3, i32(len(part)), width, i32(frame), box, twice, mixed, blocks))
        if implicit is not None:              # its columns change before the ring copies them
            fields = [getattr(state, name) for name in BIN_SPECIES]
            ieva.solve_updated_rows(state, fields, implicit[1], mu3, dt3, ring=cfg.spec_zone)
            if not lateral_bc.apply_flow_dependent_list(fields, ru3, rv3, cfg.spec_zone):
                raise RuntimeError("the spectral bins' flow boundary did not launch")


def keep_mixing(state, launch) -> None:
    """The step's metrics, once formed: ``launch(first, bins, spare, value, rate, box, marks, before_value, before_rate, blocks)`` mixes the bins
    from ``first`` on, and returns whether it wrote the group (the time-t values, the mixing rates, their marks) or left the rates as plain rows in ``spare``."""
    step = groups.step_of(state)
    if step is not None:
        step.mixing = launch


def _unit(order: int, last: bool):
    import cupy as cp
    from gpuwm.core.dycore_fast import FAST_UNIT_OPTIONS
    from gpuwm.core.kernels import _load_module_preserving_subnormals
    key = (int(cp.cuda.Device().id), order, last)
    unit = _UNITS.get(key)
    if unit is None:
        source = (Path(__file__).parent / "kernels" / "fast_sbm_transport.cu").read_text(encoding="utf-8")
        unit = _UNITS[key] = _load_module_preserving_subnormals(
            f"fast_sbm_transport[{order},{'last' if last else 'stages'}]", source, tuple(FAST_UNIT_OPTIONS) + (
                f"-DVORDER={order}", f"-DBINS_LAST={int(last)}", f"-DLANES={2 if last else SIDE}", f"-DH={LAST_ROWS}", f"-DBH={WALK_ROWS}", f"-DLEVELS={WALK_LEVELS}",
                "-maxrregcount=128"))
    return unit


#: arwen_plus_mixing's shared launch with its result, and the cell's own time-t value, written into a group. A block that reads
#: nothing but zeros has no fluxes to work out.
_MIXING = (
    ("void arwen_plus_smag_s_shared_v4(", "void arwen_plus_smag_s_group_v4("),
    ("    int bx, int by)\n{\n    __shared__ float4 halo[9 * 33];",
     "    int bx, int by, real* __restrict__ value, real* __restrict__ rate, GroupBox box,\n"
     "    unsigned long long* __restrict__ marks, const unsigned long long* __restrict__ before_value,\n"
     "    const unsigned long long* __restrict__ before_rate, GroupBlocks blocks)\n{\n    __shared__ float4 halo[9 * 33];"),
    ("                dst[at + a * plane] = val;",
     "                size_t cell = ((size_t)((sid >> 2) * nz + k + a) * box.sy + j + box.oy) * box.sx + i + box.ox;\n"
     "                value[4 * cell + (sid & 3)] = f[a][center];\n"
     "                rate[4 * cell + (sid & 3)] = val;\n"
     "                if (__float_as_uint(f[a][center]) || (__float_as_uint(val) & 0x7fffffffu)) seen |= 1u << a;"),
    ("    #pragma unroll 1\n    for (int sid = begin; sid < end; ++sid) {\n        const real* src",
     "    unsigned seen = 0;\n    #pragma unroll 1\n    for (int sid = begin; sid < end; ++sid) {\n        const real* src"),
    ("            f[1][pos2] = side.b;\n        }\n        __syncthreads();\n",
     "            f[1][pos2] = side.b;\n        }\n"
     "        auto some = [](const Column& v) {\n"
     "            return __float_as_uint(v.a) | __float_as_uint(v.b) | __float_as_uint(v.outer.x) | __float_as_uint(v.outer.y)\n"
     "                | __float_as_uint(v.outer.z) | __float_as_uint(v.outer.w);\n"
     "        };\n"
     "        if (__syncthreads_or(some(main) | some(side))) {\n"),
    ("yr.y + yl.y, yr.w + yl.w);\n        }\n        __syncthreads();\n    }\n",
     "yr.y + yl.y, yr.w + yl.w);\n        }\n        __syncthreads();\n"
     "        } else if (in_cell) {\n"
     "            for (int a = 0; a < 2 && k + a < nz; ++a) {\n"
     "                size_t cell = ((size_t)((sid >> 2) * nz + k + a) * box.sy + j + box.oy) * box.sx + i + box.ox;\n"
     "                size_t home = GROUP_MARKS(sid >> 2, j, i) + ((k + a) >> 6);\n"
     "                if (!before_value || (before_value[home] >> ((k + a) & 63) & 1)) value[4 * cell + (sid & 3)] = 0.0f;\n"
     "                if (!before_rate || (before_rate[home] >> ((k + a) & 63) & 1)) rate[4 * cell + (sid & 3)] = 0.0f;\n"
     "            }\n"
     "        }\n"
     "        if ((sid & 3) == 3 || sid + 1 == end) {      // the marks of a pack: a warp's cells lie in at most two blocks of 32\n"
     "            for (int a = 0; a < 2 && k + a < nz; ++a)\n"
     "                for (int side = 0; side < 2; ++side) {\n"
     "                    bool mine = in_cell && (seen >> a & 1) && (i >> 5) == (i0 >> 5) + side;\n"
     "                    if (__any_sync(0xffffffffu, mine)) {\n"
     "                        bool west = __any_sync(0xffffffffu, mine && (i & 31) < 3), east = __any_sync(0xffffffffu, mine && (i & 31) > 28);\n"
     "                        if (tx == 0) {\n"
     "                            unsigned long long bit = 1ull << ((k + a) & 63);\n"
     "                            unsigned long long* home = marks + GROUP_MARKS(sid >> 2, j, i0 + 32 * side) + ((k + a) >> 6);\n"
     "                            atomicOr(home, bit);\n"
     "                            if (west) atomicOr(home + blocks.words, bit);\n"
     "                            if (east) atomicOr(home + 2 * blocks.words, bit);\n"
     "                            if ((j & 7) < 3) atomicOr(home + 3 * blocks.words, bit);\n"
     "                            if ((j & 7) > 4) atomicOr(home + 4 * blocks.words, bit);\n"
     "                        }\n"
     "                    }\n"
     "                }\n"
     "            seen = 0;\n"
     "        }\n"
     "    }\n"),
)


def group_mixing_source(text: str) -> str:
    for old, new in _MIXING:
        if text.count(old) != 1:
            raise ValueError("the shared mixing launch changed: " + old.strip().splitlines()[0])
        text = text.replace(old, new)
    return "\nstruct GroupBox { int nz, ny, nx, sy, sx, oy, ox; };\nstruct GroupBlocks { int across, along, words; };\n" \
        "#define GROUP_MARKS(part, j, i) (((size_t)((part) * blocks.along + ((j) >> 3)) * blocks.across + ((i) >> 5)) * (5 * blocks.words))\n" + text
