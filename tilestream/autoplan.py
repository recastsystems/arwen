"""Choose the tiling, so that nobody has to choose a tile size ever again.

``run_tiled`` takes a tile size, a buffer count and a halo.  All three are
traps, and two of them are silent:

* **the halo.**  Too small is bit-wrong AND faster, so a benchmark rewards
  it and a one-step test certifies it (``harness.halo_radius``'s docstring
  has the numbers: halo 13 at ``full+MYNN+Noah-MP`` is bit-exact at N=1 and
  wrong in 111 carriers at N=8).  This module never measures a halo.  It
  copies ``harness.halo_radius(cfg)`` and refuses to accept an override.
* **the tile size.**  Too big does not fit; too small spends the card on
  halo cells (MEASURED: a 160-cell window on a 1024^2 dry domain does 1.56x
  the necessary work and takes 1.36x the time); and a tile that does not
  DIVIDE the domain multiplies the ring arena by 4.2x (MEASURED: 3276^2
  costs 24.46% of the store at tile 512 and 5.84% at tile 546).
* **the buffer count.**  Worth ~32% when it fits and an out-of-memory crash
  when it does not, and whether it fits turns on a question this module had
  to answer with a measurement -- see below.

Give it a ``RunConfig`` and a :class:`Machine` and it answers: resident or
tiled; if tiled, what tile, how many buffers, how much pinned host RAM; and
if neither, WHICH resource is binding.  ``python -m tilestream.autoplan``
prints the plan and the reasoning for it.


THE COST MODEL, AND THE QUESTION NOBODY HAD CHECKED
---------------------------------------------------
The project's working figure was "~2.5 GiB FIXED plus ~656 B/cell, both for a
resident domain and for each tile buffer".  If the fixed part really were per
buffer, ``nbuffers=2`` would cost 5 GiB of fixed on a 12 GB card and the
overlap would be unaffordable there.  MEASURED instead, by building 1..4
physics states in ONE process and reading ``cudaMemGetInfo`` after each
(``--measure`` re-runs it)::

    full+MYNN+Noah-MP, 128^2 x 49, RTX 4090
        buffer 1   3392 MiB      buffer 3   1336 MiB
        buffer 2   1332 MiB      buffer 4   1340 MiB

The first buffer costs 2.0 GiB more than every buffer after it.  **The fixed
part is per PROCESS, not per buffer** -- and it has to be, because CUDA
context, module code and the RRTMGP k-distribution tables are process-wide.
What IS per buffer is much smaller, and only one rung has any of it at all:

===================  ==============  =============  ==========  ============
rung                 process fixed   buffer fixed   B/cell      carrier B/cell
===================  ==============  =============  ==========  ============
dry                       128 MiB          0 MiB     155           32.3
mp10 (moist only)          96 MiB        200 MiB     391          181.0
full(real74)+KF          3232 MiB         16 MiB     541          233.3
full+MYNN+Noah-MP        2560 MiB       1024 MiB     612          279.5
===================  ==============  =============  ==========  ============

so the model this module plans with is

    VRAM = context + process_fixed + nbuffers * (buffer_fixed + b * cells)

The consequence is the whole point: a second buffer on a 12 GB card costs
``buffer_fixed + b * window_cells``, NOT another 2.5 GiB, so overlap is
affordable on a small card and the planner takes it.  Three ways this could
have been got wrong and was not: the numbers come from a fit over 29 points
spanning k = 1..4 buffers and 0.8 to 20 Mcell on two different cards (4090
and 5090, agreeing to 6% on ``b`` at every rung); the fit is non-negative, so
none of the three terms is an artefact of the other two absorbing a sign; and
the worst UNDER-prediction over all points is -4.3%, which is what
:data:`VRAM_SAFETY` covers.

MULTIPLE DOMAINS IN ONE PROCESS
--------------------------------
The measurement above says the fixed part is per PROCESS.  A tree of nested
domains is ONE process, so the same sentence applies to DOMAINS and not only
to buffers, and :meth:`Footprint.process_overhead_bytes` is the part a second
domain does not pay again::

    VRAM(tree) = process_overhead + SUM over domains of marginal_bytes(d)

``gpuwm.core.streaming.steppers_for_tree`` charges it exactly once.  It used
to charge ``vram_bytes`` -- context INCLUDED -- once per domain, which at the
``full`` rung is 3.760 GiB of phantom bytes for every domain after the first:
7.519 GiB on a three-domain tree, enough that a tree priced at 12.41 GiB was
refused outright on a 16.30 GiB card.

THE RADIATION TRANSIENT, AND WHY IT IS A RESERVATION AND NOT A CLAIM
---------------------------------------------------------------------
The cost model above prices what a forecast HOLDS.  A radiation step also
allocates, uses and frees a working set that nothing holds between calls, and
on the measured three-domain run below that transient was **+2.74 GiB** -- a
fifth of the whole forecast, recurring every radiation period and lasting
60-75 s of it.  Ignoring it is not conservative in either direction: it makes
the planner spend the bytes on a bigger tile and then meet the transient at
the first radiation call.

It is charged as a RESERVATION against free VRAM (see :func:`budget_for`),
not as a claim added to a domain's price, and it REPLACES the percentage
:data:`VRAM_HEADROOM` rather than stacking on it -- that guess exists for
exactly these first-use transients, so charging both counts the same bytes
twice.  All three of those choices are decided by the same measurement, a
9/3/1 km three-domain Poland forecast on node 1's 15.92 GiB (16,303 MiB)
card with 15.245 GiB free, RTE+RRTMGP at 49 levels:

======================================  ==========  =========================
quantity                                     GiB    source
======================================  ==========  =========================
d01 200x160x49 resident                      4.614   this model, MATCHED
d02 402x300x49 resident                      6.932   this model, MATCHED
predicted total, d03 tiled 175x375          12.358   this model
measured steady state                       12.72    NVML, -2.9% miss
measured radiation peak                     15.46    NVML, +2.74 over steady
peak headroom against the card               0.456   467 MiB, and it RAN
the tiling one step larger (350x250)        ~14.34   would peak 17.08: DEAD
======================================  ==========  =========================

Both arms are measured, and together they pin the arithmetic:

* as a CLAIM the tree prices 12.358 + 2.74 = 15.098 GiB against a 14.025 GiB
  budget and the run that completed is refused;
* as a reservation STACKED on the 8% headroom the budget is
  15.245 - 1.22 - 2.74 = 11.285 GiB, which buys a 175x250 tile -- 20 tiles
  where 12 ran, so a run that worked is planned slower for no reason;
* as a reservation REPLACING the headroom the budget is
  15.245 - 2.74 = 12.505 GiB, which selects 175x375 -- the tiling that
  actually ran -- and refuses 350x250, the tiling that would have died.

Only the third arm reproduces the observation on both sides, so that is the
one implemented.  :data:`RADIATION_TRANSIENT_BYTES` is the measured number and
the rungs that do not run RRTMGP carry zero.

WHAT THE CONSTANT DOES NOT YET KNOW.  It was measured at ONE column count and
one ``nz``; the run's own instrumentation says it "will not grow: RRTMGP's
workspace is a function of column count, which is fixed", and the same figure
priced both tilings above, so it is carried as a per-PROCESS constant rather
than scaled by a law nobody has measured.  ``gpuwm.core.preflight``'s
shape-derived transient rail computes 1.464 GiB for this same tree -- 1.9x
under the measurement -- so the two rails disagree and the measurement wins
here.  ``tilestream.rrtmgp_ceiling`` already forces a radiation step and reads
the pool; running it at two or three column counts is what would turn this
constant into a slope.

Two things in the table deserve a second look.  ``full(real74)+KF`` has
3.2 GiB of process fixed and no per-buffer fixed; ``full+MYNN+Noah-MP`` has
2.6 GiB of process fixed and 1.0 GiB per buffer.  MYNN and Noah-MP move a
gigabyte of workspace from process scope to driver scope, so the rung with
the SMALLER one-time cost is the expensive one to run two buffers of.  And
the per-cell figures are 541-612 B/cell, not the 656 the project had been
using -- 7 to 20% high, which at the 5395^2 capacity headline is a third of a
tile.


WHAT THE PLANNER OPTIMISES, AND WHAT IT REFUSES TO OPTIMISE
-----------------------------------------------------------
Subject to VRAM and pinned-host budgets, it minimises

    redundancy(tile) / overlap_gain(nbuffers)

where ``redundancy = ntiles_x*ntiles_y*(Tx+2h)*(Ty+2h) / (nx*ny)`` -- the
useful work divided into the work actually done, which counts a ragged
trailing tile's waste automatically because ``plan_tiles`` gives every tile
the SAME compute window and only the trailing interiors shrink.

It does NOT try to optimise the compute window for occupancy, because that
turned out not to be the effect it was assumed to be.  MEASURED here, a
monolithic dry step in ns per cell against the window edge:

    4090   128: 5.115   192: 3.692   256: 3.713   512: 4.109   1280: 4.539
    5090   128: 4.527   192: 3.228   256: 2.721   512: 2.806   1280: 3.027

Both cards are within 4% of their best by a 256-cell window and slowly get
WORSE above ~640 (cache, not occupancy); full physics saturates at 256 as
well (48.5 ns/cell at 256^2 on the 4090 against 82.8 at 128^2).  So "never
benchmark below ~500 cells" is a rule about the TILING TAX and not about the
arithmetic rate of the window.  :data:`MIN_COMPUTE_WINDOW` is therefore a
warning threshold, not a constraint.

Radiation and cumulus fired ZERO times inside every window timed above
(``radt=12 min`` and ``cudt=5 min`` against ``dt=3 s`` are 240 and 100 steps
apart, and the driver's ``call_counts`` were read on both sides to prove it);
sfclay/Noah-MP/PBL fired every step.  Those curves are a fast-cadence step,
which is 239 of every 240.

And the tiling tax itself, MEASURED against the objective it is supposed to
justify -- 1024^2 dry on a 4090, VRAM store so PCIe is out of it, nbuffers=2,
150 steps per call:

    tile  window  tiles  redundancy   tax    tax/redundancy
     128     160     64      1.562    1.359      0.870
     256     288     16      1.266    1.217      0.961
     512     544      4      1.129    1.346      1.192

Redundancy predicts the measured tax within 13% over an 8x range of tile
size, which is what makes it a usable objective.  It is not a perfect one:
the best row here is the MIDDLE tile, and the largest tile -- which this
planner would choose -- came out 10.6% worse than it.  Two effects pull
against each other and redundancy only sees one: a bigger window has lower
redundancy but a slightly worse arithmetic rate (the curve above), and four
tiles against two buffers leaves the pipeline almost nothing to overlap.  The
second is the more likely culprit and it is why a plan with fewer than three
tiles per buffer says so.  A one-configuration result is not enough to
rebuild the objective on, so the objective stands and the caveat is stated.

A warning for anyone who repeats that measurement: ``run_tiled`` builds its
``nbuffers`` tile states on every CALL, and a 544-cell dry buffer takes 3.3 s
to build.  At 4 steps per call that is 1650 ms/step of construction against
244 ms/step of physics, and the tax comes out at 8.7x with the largest tile
looking WORST by a factor of four.  At 30 steps the tile-512 row still read
2.25x.  Only at 150 steps do the numbers above stop moving.


HOST RAM, AND WHY /proc/meminfo IS NOT ALLOWED TO ANSWER
--------------------------------------------------------
``hoststore`` will not pin more than 47% of MemTotal and page-locking walls
at 50% of it, both MEASURED.  But inside a container ``/proc/meminfo`` is the
HOST's -- on the box these constants were measured on it reports 503 GiB
while ``/sys/fs/cgroup/memory.max`` says 241.7 GiB, and a store sized from
the first number is a plan to be OOM-killed.  :meth:`Machine.detect` reads
the cgroup limit first, takes the smaller of the two, and refuses to guess at
all if it can see it is containerised and there is no limit to read.

``/proc/meminfo`` is the LINUX source, not the only one.  Windows has no
procfs, so :func:`_host_memtotal` asks the OS directly there
(``GlobalMemoryStatusEx``/``ullTotalPhys``), and the cgroup reads simply
find nothing and answer ``None`` -- which is the correct answer for a box
that is not containerised.  A planner that had no host source on Windows
did not fall back to a guess, it RAISED, and because
:func:`gpuwm.core.streaming.decide` probes the machine before it reads the
configured budget, that refusal stood in front of every ``[tiles]`` run on
the platform the product's own front door ships on -- including the ones
that configured ``host_budget_bytes`` precisely to say what the budget was.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import cache, lru_cache
import os
import sys
from typing import Any, NamedTuple, Sequence

from gpuwm.core import edge_store
from tilestream import card_home
from tilestream import harness as _harness
from tilestream import spec as _spec
# Read without the planner by a pinned tiling, so they stand with the tile geometry.
from tilestream.spec import (  # noqa: F401
    _forced, align_host_rows, edge_band, is_periodic_x, is_periodic_y)
from tilestream.host_limit import HALF_WALL_FRACTION

GIB = 1 << 30
MIB = 1 << 20


# --------------------------------------------------------------------------
# measured constants
# --------------------------------------------------------------------------

#: VRAM an initialised CUDA process holds before any model exists, MEASURED at
#: 397 MiB on a headless RTX 4090 (CUDA 13, CuPy 14.1.1).  It is charged once,
#: not per buffer.  :meth:`Machine.detect` budgets against FREE VRAM, so a
#: desktop compositor's share is already excluded and this covers only us.
CUDA_CONTEXT_BYTES = 400 * MIB

#: Worst under-prediction of the fitted model over all 29 measured points was
#: -4.3% (dry, 1152^2, where CuPy's pool rounding runs ahead of the fit).  A
#: planner that under-predicts hands out a tile that OOMs three hours into a
#: forecast, so the model is inflated past its worst measured miss.
VRAM_SAFETY = 1.06

#: The staggered ``+1`` columns make a store slightly dearer per cell than the
#: flat figure; MEASURED at 279.7 B/cell at 128^2 against 279.5 at 384^2, i.e.
#: 0.07%, so 1% covers it everywhere a real domain lives.
STORE_SAFETY = 1.01

#: Below this compute-window edge the TILING TAX -- halo redundancy plus
#: per-tile overhead -- is what stops being negligible; the window's own
#: arithmetic rate is flat from ~256 up (see the module docstring).  This is a
#: warning threshold, never a constraint: on a 12 GB card at full physics
#: there may be no window this large, and running is better than refusing.
MIN_COMPUTE_WINDOW = 500

#: What a second buffer is worth: gathers for tile i+1 overlap compute for
#: tile i.  1.32x on dry, measured by this project before this module existed.
#: A third buffer is taken only when it costs nothing, so it carries no
#: separate credit here.
OVERLAP_GAIN = 1.32

#: Tiles per buffer below which the pipeline has little left to overlap.  In
#: the measured tax curve the four-tile / two-buffer row is the one where the
#: largest tile lost to a smaller one despite less redundancy; three is a
#: threshold for saying so, not a measured cliff.
MIN_TILES_PER_BUFFER = 3

#: Candidates within this band of the best redundancy are decided on ring
#: arena instead, because redundancy does not price the arena and the arena is
#: what raggedness actually costs: MEASURED 5.84% of the store at 3276^2/546
#: (exact) against 24.46% at 3276^2/512 (13 ragged tiles), 4.2x the arena for
#: 6.6% of the tile.
#:
#: Note this is a strictly better rule than "prefer a tile that divides the
#: domain", and it disagrees with it in a case that comes up: on nx=4098
#: (= 2*3*683) the exact ladder jumps from 683 to 1366, so a 1025 tile leaves
#: a 1023-cell trailing tile -- ragged by two cells.  That tiling has BOTH
#: less redundancy (1.065x against 1.096x) and less arena (1.6% against 2.3%)
#: than the exact 683 one.  Raggedness is expensive when the trailing tile is
#: much narrower than the others, not when it is merely unequal, and the arena
#: is the quantity that knows the difference.
ARENA_TIE_BAND = 0.05

#: A ring arena above this fraction of the store is called out.  An exact
#: tiling at a realistic tile size measured 2-6%; the badly ragged plans
#: measured 22-25%.
EXPENSIVE_ARENA = 0.10

#: The most halo work a tiling may do, as a multiple of the necessary work,
#: before :func:`plan` refuses it.  ``[tiles] max_redundancy`` replaces it
#: and ``false`` lifts it; ``mode = "auto"`` never lifts it on its own.
#:
#: THE BREAKAGE IT PREVENTS is a streamed step fifty or more times the
#: resident step, which a user cannot tell from a hang.  MEASURED
#: 2026-09-26: on a card that missed a 206x204x49 domain's resident budget
#: by 0.3 GB, auto dropped this limit and swept the domain in 1,190 tiles
#: of 6x6 at 49.95x; each 15 s step took 237-547 s against 0.6-1.9 s
#: resident on the same card, so a 24 h forecast would have run for about
#: 16 days.
#:
#: WHAT IT DOES NOT BOUND is the tile count.  A domain much larger than
#: the card still streams in many tiles within the limit, and every tile
#: past nine is priced by :func:`gpuwm.core.pace.estimate_pace`, so the
#: review quotes that cost before the run.
#:
#: WHY 4.0 AND NOT ANOTHER NUMBER, measured by
#: ``tilestream/bench_tile_overhead.py`` on an idle RTX 5070 Ti under
#: Linux (192x192x49 full physics, halo 16, one buffer): the streamed step
#: as a multiple of the resident step was 3.8x at 1.78x redundancy, 6.0x at
#: 2.25x, 9.6x at 2.78x and 16x at 4.0x, then 50x at 5.44x, 61x at 9.0x,
#: 174x at 13.4x and 288x at 25x.  The cliff is between 4.0x and 5.44x,
#: where a window stops being much wider than its two halos and the fixed
#: cost every tile pays (18 ms a step in that sweep's fit) outgrows its
#: columns.  At and below the limit :func:`gpuwm.core.pace.estimate_pace`
#: quotes the slower step, per tile and per redundancy, so the review says
#: what it costs.
MAX_REDUNDANCY = 4.0

#: Fraction of MemTotal that may be pinned.  ``hoststore`` measured the wall
#: at 0.4998 x MemTotal and refuses past 0.47; this is that refusal, restated
#: where the plan is made rather than where the allocation fails.  It is the
#: share of Windows, WSL2 and of a computer described by its size alone;
#: :meth:`Machine.detect` asks ``tilestream.host_limit`` for this one's.
PINNED_FRACTION = HALF_WALL_FRACTION

#: VRAM left unplanned, on top of :data:`VRAM_SAFETY`.  CuPy's pool fragments
#: across a long run, cuFFT/cuBLAS workspaces appear on first use, and the
#: cost of being wrong is a dead forecast.  It is a PERCENTAGE GUESS at those
#: transients; where one of them has been measured instead, the measurement
#: replaces this rather than adding to it -- see :func:`budget_for`.
VRAM_HEADROOM = 0.08

#: The RRTMGP radiation call's per-process TRANSIENT working set, by rung.
#: MEASURED at +2.74 GiB over steady state on the three-domain 9/3/1 km run
#: in the module docstring (NVML: 13,030 MiB steady, excursions to
#: 15,700-15,836 MiB every ~5.8 min lasting 60-75 s, which is exactly the
#: radiation period).  It is allocated, used and freed inside one call, so it
#: is reserved from the budget and never added to a domain's price, and it is
#: charged ONCE per process because the chunk workspace is shared and the
#: domains of a tree step strictly sequentially.
#:
#: The two RRTMGP rungs carry the same figure: the transient measured is the
#: RADIATION one, and MYNN's and Noah-MP's own per-call transients are not in
#: it and have not been measured here.  The rungs without radiation carry
#: zero, which is why every dry and moist plan is byte-identical to what it
#: was before this constant existed.
RADIATION_TRANSIENT_BYTES: dict[str, int] = {
    "dry": 0,
    "moist": 0,
    "full": int(2.74 * GIB),
    "full+mynn+noahmp": int(2.74 * GIB),
}


@dataclass(frozen=True)
class Footprint:
    """The VRAM and host-store cost of one physics rung, MEASURED.

    ``process_fixed_bytes`` is charged once per process; ``buffer_fixed_bytes``
    once per tile buffer; ``bytes_per_cell`` per cell of each buffer's compute
    WINDOW (not of the domain).  ``store_bytes_per_cell`` is the carrier
    inventory -- what a pinned host store actually holds -- and is a different
    and much smaller number than the VRAM per-cell, because a resident state
    also carries scratch, tendencies and physics workspace that never leaves
    the card.
    """

    rung: str
    process_fixed_bytes: int
    buffer_fixed_bytes: int
    bytes_per_cell: float
    store_bytes_per_cell: float
    source: str = "measured"
    # Grid diagnostics survive relocation and are shared by tile buffers.
    domain_fixed_bytes: int = 0
    # (nz, pressure top, selected common column cap), resolved by the owning
    # experiment. The base measured rung still supplies all other prices.
    classic_lw_context: tuple[int, float, int] | None = None
    #: False when neither radiation stream is RTE+RRTMGP: the measured
    #: transient below is the RRTMGP call's, so it is not reserved then.
    rrtmgp: bool = True
    prepared_memory: object | None = None
    #: The offline child's whole-domain build on a measured rung, the same
    #: model ``prepared_memory`` is on an itemized one (:attr:`released_child`).
    released_build: object | None = None
    # The offline NSSL host route has its own measured high-water
    # reserve on the allocation that grows with the buffer count.
    host_window_high_water: bool = False
    host_padding_bytes: int = 0
    align_writeback: bool = False
    #: The packed frame of the lateral tendencies in each buffer: its depth in rows, the bytes of one of its columns and
    #: the levels.  It follows the sides of the window, so a small window holds more of it a cell than the domain does.
    band: tuple[int, int, int] = (0, 0, 1)
    #: ``(nz, ny, nx)`` of a domain whose SASE constants are solved between the windows, in the workspace of one of them.
    closure: tuple[int, int, int] | None = None

    def domain_bytes(self, window_cells: int) -> int:
        """What the domain holds on the card beside the buffers, whichever way they are cut."""
        if self.closure is None:
            return self.domain_fixed_bytes
        from tilestream.closure_sums import work_bytes
        return self.domain_fixed_bytes + work_bytes(self.closure, window_cells)

    def band_bytes(self, window_cells: int, shape=None) -> int:
        """What that frame takes in a window; without its ``shape``, in one twice as long as wide."""
        depth, column, nz = self.band
        if not depth:
            return 0
        if shape is None:
            wide = (window_cells / nz / 2) ** .5
            shape = 2 * wide, wide
        return int(column * max(0, 2 * depth * (shape[0] + shape[1]) - 4 * depth * depth))

    @property
    def released_child(self):
        """The model of a child's build that is given back before the tiles,
        whichever way the tiles are priced; ``None`` on every other road."""
        memory = self.released_build or self.prepared_memory
        return memory if getattr(memory, "snapshot_released", False) else None

    def classic_call_bytes(self, window_cells: int) -> int:
        if self.classic_lw_context is None:
            return 0
        from gpuwm.core.rrtm_inventory import call_workspace_bytes
        nz, p_top, cap = self.classic_lw_context
        columns, remainder = divmod(int(window_cells), nz)
        if remainder:
            raise ValueError("radiation window cells must contain whole vertical columns")
        return call_workspace_bytes(columns, nz, p_top, cap)

    def buffer_bytes(self, window_cells: int, shape=None) -> float:
        """VRAM one tile buffer of ``window_cells`` costs.

        ``shape`` is the compute window ``(window_nx, window_ny)`` when the
        caller knows it.  The measured rungs price by the cell, and by the
        shape only the frame along the window's sides; the itemized prepared model prices the rectangle it is
        given, and without one prices a bound over every legal rectangle
        of that area (:meth:`gpuwm.core.prepared_tile_memory.
        PreparedTileMemory.sizing_shape`).
        """
        if self.prepared_memory is not None:
            return self.prepared_memory.buffer_bytes(window_cells, shape)
        return self.buffer_fixed_bytes + self.bytes_per_cell * window_cells + self.band_bytes(window_cells, shape)

    def vram_bytes(self, window_cells: int, nbuffers: int, shape=None) -> float:
        """VRAM a process holding ``nbuffers`` such buffers costs, with safety.

        ONE domain in ONE process.  A caller pricing a SECOND domain into a
        process that already holds one wants :meth:`marginal_bytes`, which
        is this number without the part the process already paid.
        ``shape`` as in :meth:`buffer_bytes`.
        """
        if self.prepared_memory is not None:
            model = self.prepared_memory
            price = model.vram_bytes(window_cells, nbuffers, shape)
            # A nest priced from the ledger of the main domains has the highest reading in its price already.
            if self.host_window_high_water and not getattr(model, "nest_route", False):
                # 300m-storms, two 366x331 buffers: 14,633 MiB peak vs
                # 13,462 priced. Of this, 12,412 MiB was buffer storage.
                # Round the 9.44% miss up and take max with the build.
                _bufs_fn = getattr(model, "buffers_bytes", None)
                buffers = (_bufs_fn(window_cells, nbuffers, shape)
                           if _bufs_fn is not None
                           else nbuffers * self.buffer_bytes(window_cells, shape))
                high = model.process_overhead_bytes + (11 * buffers + 9) // 10
                if getattr(model, "offline_non_pool_bytes", 0) or getattr(model, "offline_tiles", None):
                    high += model.forcing_bank_bytes(
                        *model._shape_for(window_cells, shape), nbuffers)
                price = max(price, high)
            return price
        raw = (CUDA_CONTEXT_BYTES + self.process_fixed_bytes + self.domain_bytes(window_cells)
               + nbuffers * self.buffer_bytes(window_cells, shape))
        # The empirical rung already reserves a radiation call separately
        # in budget_for. Charge only the excess of this actual window/cap;
        # adding the entire classic call would charge that reserve twice.
        classic = self.classic_call_bytes(window_cells) * VRAM_SAFETY
        excess = max(0, classic - self.radiation_transient_bytes)
        stepping = raw * VRAM_SAFETY + excess
        if self.released_build is not None:
            return max(stepping, self.released_build.build_card_bytes())
        return stepping

    @property
    def process_overhead_bytes(self) -> float:
        """The part of :meth:`vram_bytes` a SECOND domain does not pay again.

        The CUDA context, the module images and the rung's k-distribution
        tables are process-wide -- that is the measurement the module
        docstring reports for tile BUFFERS, and the same fact holds for
        DOMAINS, because a tree of domains is one process too.  Charging
        this once per domain was worth 3.76 GiB of phantom bytes per extra
        ``full``-rung domain; see MULTIPLE DOMAINS IN ONE PROCESS above.
        """
        if self.prepared_memory is not None:
            return self.prepared_memory.process_overhead_bytes
        return (CUDA_CONTEXT_BYTES + self.process_fixed_bytes) * VRAM_SAFETY

    def marginal_bytes(self, window_cells: int, nbuffers: int, shape=None) -> float:
        """VRAM one MORE domain costs in a process that already runs one."""
        return self.vram_bytes(window_cells, nbuffers, shape) \
            - self.process_overhead_bytes

    def terms(self, window_cells: int, nbuffers: int, shape=None) -> dict:
        """Every term of :meth:`vram_bytes`, named, for a refusal to print.

        Byte-valued entries end in ``_bytes``; the rest are labels.  The
        itemized prepared model reports its own itemization; a measured rung
        reports the affine fit it is: the CUDA context, the rung's fixed
        costs, the per-cell rate times the window times the buffers, the
        safety factor and the reserved radiation transient.
        """
        if self.prepared_memory is not None:
            terms = dict(self.prepared_memory.terms(window_cells, nbuffers, shape))
            if self.host_window_high_water:
                price = self.vram_bytes(window_cells, nbuffers, shape)
                terms["window_margin_bytes"] = price - terms["vram_bytes"]
                terms["vram_bytes"] = price
            terms["rung"] = self.rung
            return terms
        nbuffers = int(nbuffers)
        window_cells = int(window_cells)
        per_buffer = self.buffer_bytes(window_cells, shape)
        raw = (CUDA_CONTEXT_BYTES + self.process_fixed_bytes + self.domain_bytes(window_cells)
               + nbuffers * per_buffer)
        classic = self.classic_call_bytes(window_cells) * VRAM_SAFETY
        excess = max(0, classic - self.radiation_transient_bytes)
        return {
            "rung": self.rung,
            "window": (f"{int(shape[0])}x{int(shape[1])} = {int(shape[0]) * int(shape[1]):,} columns"
                       if shape is not None else f"{window_cells:,} cells"),
            "buffer/per_cell": f"{self.bytes_per_cell:.1f} B/cell x {window_cells:,} cells",
            "buffer/fixed_bytes": int(self.buffer_fixed_bytes),
            **({"buffer/edge_frame_bytes": self.band_bytes(window_cells, shape)} if self.band[0] else {}),
            "buffer/total_bytes": int(per_buffer),
            "buffers": f"{nbuffers} x {per_buffer / GIB:.3f} GiB",
            "buffers_bytes": int(nbuffers * per_buffer),
            "fixed/cuda_context_bytes": int(CUDA_CONTEXT_BYTES),
            "fixed/process_bytes": int(self.process_fixed_bytes),
            "fixed/domain_bytes": int(self.domain_bytes(window_cells)),
            "safety": f"x {VRAM_SAFETY:.2f}",
            "classic_lw_excess_bytes": int(excess),
            "radiation_transient_bytes": int(self.radiation_transient_bytes),
            "vram_bytes": int(self.vram_bytes(window_cells, nbuffers, shape)),
        }

    def resident_bytes(self, cells: int) -> float:
        """VRAM the whole domain costs with no tiling: one buffer, no halo."""
        return self.vram_bytes(cells, 1)

    def marginal_resident_bytes(self, cells: int) -> float:
        """:meth:`resident_bytes` for a domain that is not the first."""
        return self.marginal_bytes(cells, 1)

    @property
    def radiation_transient_bytes(self) -> int:
        """The rung's per-process radiation transient, RESERVED not claimed.

        Zero for a rung this project has not measured one on, which is the
        accurate answer and also the one that leaves every dry and moist plan
        exactly where it was; see :data:`RADIATION_TRANSIENT_BYTES`.
        """
        if self.prepared_memory is not None:
            # Its independently retained unfused LW/SW storage is already
            # inside vram_bytes, including the actual radiation peak.
            return 0
        if not self.rrtmgp:
            # The 2.74 GiB is the RRTMGP call's working set.  A run on RRTM
            # longwave and Dudhia shortwave (NCEP HiresW's ra_lw/ra_sw 1/1)
            # makes no RRTMGP call; its classic LW call is priced from its
            # own window (classic_call_bytes).  Breakage this prevents: the
            # HiresW HI row (399 x 319 x 50, 2.17 GiB prepared) was priced
            # at 8.95 GiB resident on a 16 GiB card and sent to the host
            # tile store and CPU preparation (2.9.12, 2026-11-06).
            return 0
        return int(RADIATION_TRANSIENT_BYTES.get(self.rung, 0))

    def store_bytes(self, cells: int) -> float:
        """Pinned host bytes one full-domain carrier store costs."""
        return (self.store_bytes_per_cell * cells + self.host_padding_bytes) * STORE_SAFETY


#: MEASURED on an RTX 4090 (rented, headless) and an RTX 5090 (local, sharing
#: the card with a desktop), CUDA 13 / CuPy 14.1.1, by non-negative least
#: squares over 1..4 buffers x 0.8..20 Mcell.  Each entry is the CONSERVATIVE
#: envelope of the two cards, because the planner is asked about machines it
#: cannot see.  Per-card values, ``(process MiB, buffer MiB, B/cell)``:
#:
#: ==================  ====================  ====================
#: rung                4090                  5090
#: ==================  ====================  ====================
#: dry                 54,     0,   154.3    122,    0,   149.0
#: mp10                70,   193,   389.6     88,  185,   390.4
#: full(real74)+KF     2720,    9,   540.8   3228,    9,   540.8
#: full+MYNN+Noah-MP   2024,  907,   611.2   2551,  974,   574.4
#: ==================  ====================  ====================
#:
#: The two cards agree on ``B/cell`` to 6% at every rung and on the per-buffer
#: fixed to 8%, which is the cross-check that this is a property of the model
#: and not of one machine.  ``store_bytes_per_cell`` is the carrier inventory
#: measured directly (``physics_inventory.carrier_inventory``), and its dry
#: value reproduces the project's independently derived 32.26 B/cell.
FOOTPRINTS: dict[str, Footprint] = {
    "dry": Footprint("dry", 128 * MIB, 0, 155.0, 32.3),
    "moist": Footprint("moist", 96 * MIB, 200 * MIB, 391.0, 181.0),
    "full": Footprint("full", 3232 * MIB, 16 * MIB, 541.0, 233.3),
    "full+mynn+noahmp": Footprint("full+mynn+noahmp",
                                  2560 * MIB, 1024 * MIB, 612.0, 279.5),
}


def budget_for(machine: "Machine", fp: Footprint) -> int:
    """What ``machine`` may actually spend on a process running ``fp``'s rung.

    ``Machine.vram_budget_bytes`` withholds :data:`VRAM_HEADROOM`, a
    PERCENTAGE GUESS at the transients that appear on first use.  At the
    RRTMGP rungs one of those transients has been measured instead
    (:data:`RADIATION_TRANSIENT_BYTES`), and the measurement is the bigger
    number on any card below ~34 GiB.

    The reservation is therefore the LARGER of the two and never their sum.
    Stacking them double-counts one set of bytes, and the module docstring
    has the arithmetic: on the card this was measured on, stacking plans a
    tiling 40% smaller than the one that ran, while charging neither plans
    the tiling that would have died at the first radiation call.

    A rung with no measured transient gets exactly
    ``machine.vram_budget_bytes`` back, so every dry and moist plan is
    unmoved.

    Written as ``budget - EXCESS`` rather than as ``vram - max(...)``
    deliberately: the second form derives the headroom by subtraction, so a
    machine whose ``vram_budget_bytes`` is nonsense gets quietly clamped
    back to something plausible -- which defeats the control that breaks
    the budget on purpose to prove the tile search reads it at all.  The
    budget stays the base; only the part of the measured transient that the
    percentage has NOT already withheld comes off it.
    """
    if fp.host_window_high_water and machine.vram_headroom in (VRAM_HEADROOM, 0.0):
        # This route measures the peak, including first-use allocations,
        # directly. Replace the generic 8% guess exactly once. An explicit
        # limit is spent whole, any other headroom binds unchanged.
        return int(machine.vram_bytes)
    headroom = int(machine.vram_bytes * machine.vram_headroom)
    excess = max(0, fp.radiation_transient_bytes - headroom)
    return int(machine.vram_budget_bytes) - excess


def with_build_budget(fp: Footprint, budget: int) -> Footprint:
    """``fp`` with a child's whole-domain build held to ``budget`` on the card.

    The offline child of ``gpuwm downscale`` is built whole, copied into its
    host store and given back before any tile buffer is made.  What of that
    build is over ``budget`` goes through pinned host memory
    (:meth:`gpuwm.core.prepared_tile_memory.PreparedTileMemory.build_host_bytes`),
    so no build is a floor under every tile.  Any other footprint comes back
    as it is.
    """
    memory = fp.released_child
    if memory is None:
        return fp
    from dataclasses import replace
    held = memory.with_build_budget(budget)
    return (replace(fp, prepared_memory=held) if fp.released_build is None else
            replace(fp, released_build=held))


class CannotPlan(RuntimeError):
    """No plan exists.  ``resource`` names what is binding.

    ``resource`` is one of ``"vram"``, ``"host"``, ``"geometry"``.  It is an
    attribute rather than prose because a caller that wants to retry on a
    bigger box needs to know WHICH box to ask for.
    """

    def __init__(self, message: str, resource: str,
                 detail: dict | None = None):
        super().__init__(message)
        self.resource = resource
        self.detail = detail or {}


# --------------------------------------------------------------------------
# the rung, from the config
# --------------------------------------------------------------------------

def rung_of(cfg) -> str:
    """Which measured footprint row ``cfg`` belongs to.

    Deliberately coarse and deliberately pessimistic: a config that turns on
    radiation lands on a ``full`` row even if its scheme selectors differ from
    the ones measured, and anything with MYNN or Noah-MP lands on the dearest
    row of all.  Getting this wrong in the cheap direction hands out a tile
    that does not fit, so where the rungs are ambiguous the expensive one
    wins.  Pass ``footprint=`` to :func:`plan` to override with a measurement
    of your own configuration.

    The "is anything on at all" questions are asked of ``gpuwm.config`` and
    ``gpuwm.core.physics`` rather than of the raw selectors, because the raw
    selectors lie: ``make_config``'s dry default leaves ``ra_sw_physics`` and
    ``ra_lw_physics`` at ``-1``, which is "unset, resolve from the suite" and
    not "RRTMGP is running".  A truthiness test on those two fields alone
    plans every dry domain as though it carried 3.2 GiB of radiation.
    """
    from gpuwm.config import radiation_enabled
    # physics_inventory, not physics: that module's body imports cupy and
    # this classification runs on the estimator path (`gpuwm check` and
    # the wizard price pace through it on installs with no GPU runtime).
    from gpuwm.core.physics_inventory import physics_enabled

    pbl = int(getattr(cfg, "bl_pbl_physics", 0) or 0)
    surface = int(getattr(cfg, "sf_surface_physics", 0) or 0)
    if pbl == 5 or surface == 4:
        return "full+mynn+noahmp"
    if radiation_enabled(cfg) or physics_enabled(cfg):
        return "full"
    if bool(getattr(cfg, "moist", False)) or int(
            getattr(cfg, "mp_physics", 0) or 0):
        return "moist"
    return "dry"


def output_carrier_bytes_per_cell(cfg) -> float:
    """Bytes per domain cell of the persistent output carriers ``cfg`` enables.

    Exactly the slots the store and the tile buffers carry
    (gpuwm.core.output_diagnostics.PERSISTENT) at the shapes their
    initializer allocates, float32, spread over the nx * ny * nz cells the
    footprint is priced in.  Zero when the output controls are off.
    """
    import math
    from gpuwm.core.output_diagnostics import PERSISTENT, scratch_shapes
    shapes = scratch_shapes(cfg)
    carried = sum(4 * math.prod(shapes[slot]) for slot in PERSISTENT if slot in shapes)
    cells = int(cfg.nx) * int(cfg.ny) * int(cfg.nz)
    return carried / cells if carried and cells else 0.0


@lru_cache(maxsize=64)
def _store_shapes(cfg, *, geography=True):
    from gpuwm.core.device_inventory import state_array_shapes
    from gpuwm.core.devices_memory import inventory_shapes
    from gpuwm.core.output_diagnostics import PERSISTENT
    from gpuwm.core.physics_inventory import terrain_drag_array_shapes
    from gpuwm.state_serialization_contract import (
        STATE_DERIVED_SETUP_ARRAYS, STATE_OPTIONAL_SETUP_ARRAYS, STATE_SETUP_ARRAYS)
    state = state_array_shapes(cfg)
    output = {f"scratch/{slot}" for slot in PERSISTENT}
    shapes = {key: shape for key, shape in inventory_shapes(cfg).items()
              if key not in output}
    # The acoustic omega a tile hands to the next one, and the geography the
    # store keeps beside its carriers.
    if len(state.get("ww_pp", ())) >= 2:
        shapes["state/ww_pp"] = state["ww_pp"]
    if geography:
        for name in (*STATE_SETUP_ARRAYS, *STATE_DERIVED_SETUP_ARRAYS, *STATE_OPTIONAL_SETUP_ARRAYS):
            if len(state.get(name, ())) >= 2:
                shapes[f"state/{name}"] = state[name]
        shapes.update(terrain_drag_array_shapes(cfg))
    return tuple(shapes.values())


@lru_cache(maxsize=64)
def _itemized_store_bytes(cfg) -> int:
    from math import prod
    return 4 * sum(prod(shape) for shape in _store_shapes(cfg))


def host_row_padding_bytes(cfg, follower_slots=()):
    """Upper bound from FP32 carrier rows. Static geography stays dense."""
    from math import prod
    from gpuwm.core.output_diagnostics import PERSISTENT, scratch_shapes
    from tilestream.host_rows import PITCH
    output = scratch_shapes(cfg)
    shapes = _store_shapes(cfg, geography=False) + tuple(
        output[k] for k in PERSISTENT if k in output)
    padding = sum(prod(shape[:-1]) * (-4 * shape[-1] % PITCH) for shape in shapes
                  if len(shape) >= 2 and shape[-1] in (cfg.nx, cfg.nx + 1))
    return padding + len(set(follower_slots)) * cfg.ny * (-4 * cfg.nx % PITCH)


def with_aligned_rows(fp, cfg, options=None):
    """Price the padded store and each buffer's right-edge transfer slab.

    Charge the slab to the step before taking the maximum with the
    detached build. A saturated build must still be able to spill.
    """
    from dataclasses import replace
    if fp.align_writeback:
        return fp
    slots = getattr(getattr(options, "follower_context", None), "slots", ())
    slab = 16 * MIB
    model = fp.prepared_memory
    if model is not None:
        from gpuwm.core.child_price_terms import with_known_prices
        model = with_known_prices(replace(model, writeback_bytes=slab, _cache={}))
    return replace(fp, align_writeback=True, host_padding_bytes=host_row_padding_bytes(cfg, slots),
                   buffer_fixed_bytes=fp.buffer_fixed_bytes + slab, prepared_memory=model)


def itemized_store_bytes(cfg) -> int:
    """Host bytes one whole-domain store of ``cfg`` holds, counted by name.

    The carriers of :func:`gpuwm.core.devices_memory.inventory_shapes`, the
    acoustic omega and the geography. The operational output carriers are
    :func:`output_carrier_bytes_per_cell`'s, and are left to it.

    Breakage this prevents: the ladder of measured rungs has one store price
    for every suite with a boundary layer and radiation, 233.3 B/cell, and
    the dearest suites hold more. P3 with RUC needs 289 and MYJ with
    Kain-Fritsch 297, so ``[tiles]`` stopped both after preparation with
    "store needs 1.18 GiB but budget_bytes is 1.14 GiB" (294 x 296 x 49,
    2026-12-20).
    """
    return _itemized_store_bytes(cfg)


def footprint_for(cfg, *, rung: str | None = None, radiation_context=None,
                  follower_slots=()) -> Footprint:
    """The :class:`Footprint` to plan ``cfg`` with."""
    key = rung or rung_of(cfg)
    if key not in FOOTPRINTS:
        raise KeyError(f"unknown rung {key!r}; have {sorted(FOOTPRINTS)}")
    from dataclasses import replace
    from gpuwm.core.cfl_inventory import WRF_CFL_BYTES, wrf_cfl_recording_requested
    fp = FOOTPRINTS[key]
    cells = int(cfg.nx) * int(cfg.ny) * int(cfg.nz)
    if rung is None and cells > 0:
        # A rung's store figure is one suite's. Never price a store under
        # what this suite's own arrays add up to.
        itemized = itemized_store_bytes(cfg) / cells
        if itemized > fp.store_bytes_per_cell:
            fp = replace(fp, store_bytes_per_cell=itemized,
                         source=fp.source + "; store itemized by carrier")
    if follower_slots:
        # One independent FP32 horizontal window in each tile buffer and in
        # the canonical full-domain store. Window cells include nz; tracker
        # planes do not. Halo/ring/shadow accounting then follows the ordinary
        # carrier footprint without pricing a full-domain plane per tile.
        per_cell = 4 * len(set(follower_slots)) / int(cfg.nz)
        fp = replace(fp, bytes_per_cell=fp.bytes_per_cell + per_cell,
                     store_bytes_per_cell=fp.store_bytes_per_cell + per_cell,
                     source=fp.source + "; declared follower window carriers")
    from gpuwm.core import arwen_plus
    fused_cell = arwen_plus.tile_bytes_per_cell(cfg)
    if fused_cell:
        # ArWen+'s work planes live in each tile buffer and never in the store.  No measured rung carries them.
        fp = replace(fp, bytes_per_cell=fp.bytes_per_cell + fused_cell,
                     source=fp.source + "; ArWen+ work planes")
    depth, column = arwen_plus.tile_band(cfg)
    if depth:
        fp = replace(fp, band=(depth, column, int(cfg.nz)))
    output_cell = output_carrier_bytes_per_cell(cfg)
    if output_cell:
        # The operational output controls' carriers (interval precipitation
        # buckets, the gsd_diagnostics maxima and rel_vort) ride the store and
        # every tile buffer (gpuwm.core.streaming's persistent output slots),
        # and no measured rung carries them.  Breakage this prevents: a
        # streamed HRRR-recipe root (1562 x 926 x 50) was refused restoring its
        # store, "store needs 21.12 GiB but budget_bytes is 20.74 GiB"
        # (box D, 2026-10-21 21:xxZ).
        fp = replace(fp, bytes_per_cell=fp.bytes_per_cell + output_cell,
                     store_bytes_per_cell=fp.store_bytes_per_cell + output_cell,
                     source=fp.source + "; operational output carriers")
    if wrf_cfl_recording_requested(cfg):
        fp = replace(fp, domain_fixed_bytes=fp.domain_fixed_bytes + WRF_CFL_BYTES)
    from tilestream import whole_values
    together = whole_values.card_bytes(cfg)
    if together:
        # What the windows put together for the whole domain stands beside them; no measured rung carries it.
        fp = replace(fp, domain_fixed_bytes=fp.domain_fixed_bytes + together)
    from tilestream import closure_sums
    if closure_sums.wanted(cfg):
        # The windows give what its sums are made of by way of the host (tilestream.closure_sums.Domain).
        fp = replace(fp, closure=(int(cfg.nz), int(cfg.ny), int(cfg.nx)),
                     store_bytes_per_cell=fp.store_bytes_per_cell + closure_sums.HOST_BYTES_PER_CELL,
                     source=fp.source + "; SASE's constants over the domain")
    if radiation_context is not None and radiation_context.cam_ozone:
        from gpuwm.core.cam_ozone import memory_increment_per_cell
        device, carried = memory_increment_per_cell(cfg)
        fp = replace(fp, bytes_per_cell=fp.bytes_per_cell + device,
                     store_bytes_per_cell=fp.store_bytes_per_cell + carried,
                     source=fp.source + "; derived CAM ozone allocation bound")
    from gpuwm.config import DEFAULT_COLUMN_CHUNK, radiation_scheme_ids
    if 4 not in radiation_scheme_ids(cfg):
        fp = replace(fp, rrtmgp=False)
    if radiation_scheme_ids(cfg)[0] == 1:
        # Bare RunConfig callers retain the preflight API's shared defaults;
        # experiment routes supply their validated explicit vertical/cap pair.
        cap, top = ((DEFAULT_COLUMN_CHUNK, 5000.0) if radiation_context is None else
                    (radiation_context.column_chunk, radiation_context.p_top))
        if top == 0:
            return replace(fp, source=fp.source + "; classic LW pressure top unresolved until initialization")
        fp = replace(fp, classic_lw_context=(int(cfg.nz), float(top), int(cap)))
    return fp


def is_periodic(cfg) -> bool:
    """True when every lateral-boundary flag is off, i.e. BOTH axes wrap.

    A specified/open/nested domain is NOT periodic, and ``spec.plan_tiles``
    then requires the compute window to fit inside the domain rather than
    wrapping -- a constraint the planner has to honour, because a window
    wider than the domain is a ``ValueError`` and not a slow plan.

    THIS IS THE CONSERVATIVE ANSWER AND IT IS NOT ALWAYS THE RIGHT PLAN.
    ``open_x=True, open_y=False`` is non-periodic in x and genuinely periodic
    in y; planning both axes off this one boolean clamps the y windows and
    silently corrupts the two y-boundary tile rows (measured: nine of nine
    dry carriers after ONE step, rows 0-11 and 180-191 at every x).  A caller
    that owns a plan must ask :func:`is_periodic_x` and :func:`is_periodic_y`
    separately; this stays because "can this domain wrap at all" is still a
    question the sizing model asks.
    """
    return is_periodic_x(cfg) and is_periodic_y(cfg)


# --------------------------------------------------------------------------
# the machine
# --------------------------------------------------------------------------

#: Where the cgroup file systems are mounted, the file naming the cgroup
#: this process runs in on each hierarchy, and the kernel's memory report.
#: Module names so the readers below can be pointed at stand-in files.
_CGROUP_ROOT = "/sys/fs/cgroup"
_PROC_SELF_CGROUP = "/proc/self/cgroup"
_PROC_MEMINFO = "/proc/meminfo"

#: A cgroup v1 limit at or above this is the "no limit" sentinel (about
#: 2**63 rounded down to a page), not a limit.
_CGROUP_UNLIMITED = 1 << 62


def _cgroup_memory_limit() -> int | None:
    """The smallest memory cgroup limit binding this process, or None.

    A total, where :func:`_cgroup_memory_headroom` is room: the ceiling
    :meth:`Machine.detect` sizes the pinned host store against and
    ``gpuwm.core.streaming._host_total_bytes`` prices host RAM against.
    Every limit from the process's own cgroup up to its mount binds
    (:func:`_cgroup_memory_limits`), so the smallest is the ceiling.  None
    when no limit binds, so the caller falls back to MemTotal.

    THE BREAKAGE: this read only the mount root's ``memory.max`` (or v1
    ``memory.limit_in_bytes``).  Inside a systemd scope with
    ``MemoryMax=2G`` on a 30 GiB worker the root carries no limit, so it
    read none, the host total read 32.8 GB, the planner sized its pinned
    host store to the whole host, and the kernel killed the run at the
    scope's limit.  The renderer's and the MPAS builder's readers
    (``rw_host_memory::cgroup_memory_limit``) are held to the same table.
    """
    limits = [limit for limit, _room in _cgroup_memory_limits()]
    return min(limits) if limits else None


def _cgroup_bytes(path: str) -> int | None:
    """One cgroup file's integer, or None for absent, ``max`` or unreadable."""
    try:
        with open(path, "r", encoding="ascii") as handle:
            return int(handle.read().strip())
    except (OSError, UnicodeDecodeError, ValueError):
        return None


def _cgroup_stat_field(path: str, key: str) -> int | None:
    """The value of ``key`` in a ``memory.stat`` file, or None."""
    try:
        with open(path, "r", encoding="ascii") as handle:
            for line in handle:
                fields = line.split()
                if len(fields) >= 2 and fields[0] == key:
                    return int(fields[1])
    except (OSError, UnicodeDecodeError, ValueError):
        return None
    return None


def _cgroup_memory_headroom() -> int | None:
    """Bytes this process may still allocate under its memory cgroup limits.

    ``None`` when no limit binds it: the least room of
    :func:`_cgroup_memory_limits`.

    THE BREAKAGE: reading only the mount's root limit and never the usage
    told a process in a limited systemd scope or slice (whose
    ``memory.max`` sits below the root), or one that had already used most
    of its container's limit, that the whole host, or the whole limit, was
    free.  The renderer's reader (``rusty_weather::host_memory``, the
    ``rw-host-memory`` crate) reads the same way, and both are held to one
    table, ``host_memory_cgroup_cases.json`` in that crate.
    """
    rooms = [room for _limit, room in _cgroup_memory_limits()]
    return min(rooms) if rooms else None


def _cgroup_memory_limits() -> list[tuple[int, int]]:
    """``(limit, room)`` for every memory cgroup limit binding this process.

    Every directory from the process's own cgroup (``/proc/self/cgroup``)
    up to its mount is read (:func:`_cgroup_memory_walk`), because a limit
    on an ancestor (a systemd slice, a pod) binds as hard as one on the
    leaf.  The room is the limit minus the working set.  The file pages in
    ``memory.stat`` (``inactive_file`` and ``active_file``, v1
    ``total_inactive_file`` and ``total_active_file``) are not counted as
    used: the kernel reclaims them inside the cgroup before it kills
    anything, so a container that had read its inputs through the page
    cache still has that room.  Measured (2.9.2, the hosted-runner
    emulation, a 16 GiB cgroup after a release build of every crate): the
    cache sat on the ACTIVE list, 15 GiB of it, and counting only the
    inactive list read 0.6 GiB of room, so a CPU preparation was refused
    beside 14 GiB the kernel would have handed over.  A limit whose usage
    cannot be read is the room.  The same answer as
    ``rw_host_memory::cgroup_memory_limits``.
    """
    return [(level.limit, level.room) for level in _cgroup_memory_walk()
            if level.limit is not None]


class _CgroupMemoryLevel(NamedTuple):
    """One directory on this process's memory cgroup path, as read.

    ``limit`` is None when the directory publishes no limit (absent,
    ``max``, unreadable, or the v1 "unlimited" sentinel); ``usage`` is None
    when its usage cannot be read, and ``inactive`` (the reclaimable file
    cache: inactive and active file pages) is then 0.
    """

    limit_file: str
    limit: int | None
    usage: int | None
    inactive: int

    @property
    def room(self) -> int | None:
        """The limit minus the working set; the limit when usage is unread."""
        if self.limit is None:
            return None
        if self.usage is None:
            return self.limit
        return max(0, self.limit - max(0, self.usage - self.inactive))


def _cgroup_memory_walk() -> list[_CgroupMemoryLevel]:
    """Every memory cgroup directory on this process's path, deepest first.

    The one walk every host-memory reader in this package takes: the
    planner's total and headroom (:func:`_cgroup_memory_limits`), the tile
    host store's ``tilestream.hoststore.host_memory``, and the diagnostics
    in ``tilestream.da_stream``, ``tilestream.endure`` and
    ``tilestream.node_probe``.  From the process's own cgroup
    (``/proc/self/cgroup``) up to its mount: cgroup v2 ``memory.max``, used
    ``memory.current``; cgroup v1 ``memory.limit_in_bytes``, used
    ``memory.usage_in_bytes``.  An unreadable ``/proc/self/cgroup`` reads
    the mounts' own roots.  A directory that publishes neither a limit nor
    a usage is left out.

    THE BREAKAGE: each of those readers used to open the mount root's own
    files.  Inside a systemd scope with ``MemoryMax=2G`` on a 30 GiB worker
    the root carries no limit and, on cgroup v2, no usage, so the host
    store admitted a 3 GiB pinned store against the whole host, the DA
    ensemble report said no limit applied and the endurance trace's cgroup
    column read NaN.
    """
    memberships = []
    try:
        with open(_PROC_SELF_CGROUP, "r", encoding="utf-8") as handle:
            for line in handle.read().splitlines():
                fields = line.split(":", 2)
                if len(fields) == 3:
                    memberships.append((fields[1], fields[2]))
    except (OSError, UnicodeDecodeError):
        pass
    if not memberships:
        memberships = [("", "/"), ("memory", "/")]
    levels = []
    for controllers, relative in memberships:
        if controllers == "":
            mounts = [_CGROUP_ROOT]
            names = ("memory.max", "memory.current", ("inactive_file", "active_file"))
        elif "memory" in controllers.split(","):
            mounts = list(dict.fromkeys([os.path.join(_CGROUP_ROOT, controllers),
                                         os.path.join(_CGROUP_ROOT, "memory")]))
            names = ("memory.limit_in_bytes", "memory.usage_in_bytes",
                     ("total_inactive_file", "total_active_file"))
        else:
            continue
        limit_name, usage_name, reclaimable_keys = names
        parts = [part for part in relative.split("/") if part and part != ".."]
        for mount in mounts:
            for depth in range(len(parts), -1, -1):
                directory = os.path.join(mount, *parts[:depth])
                limit_file = os.path.join(directory, limit_name)
                limit = _cgroup_bytes(limit_file)
                if limit is not None and (limit <= 0
                                          or limit >= _CGROUP_UNLIMITED):
                    limit = None
                usage = _cgroup_bytes(os.path.join(directory, usage_name))
                if limit is None and usage is None:
                    continue
                inactive = 0
                if usage is not None:
                    stat_path = os.path.join(directory, "memory.stat")
                    inactive = sum(_cgroup_stat_field(stat_path, key) or 0
                                   for key in reclaimable_keys)
                levels.append(_CgroupMemoryLevel(limit_file, limit, usage,
                                                 inactive))
    return levels


def _in_container() -> bool:
    if os.path.exists("/.dockerenv"):
        return True
    try:
        with open("/proc/1/cgroup", "r", encoding="ascii") as handle:
            body = handle.read()
    except OSError:
        return False
    return any(tag in body for tag in ("docker", "kubepods", "containerd",
                                       "lxc", "libpod"))


@dataclass(frozen=True)
class Machine:
    """What the plan is allowed to spend.

    ``vram_bytes`` is what the card will actually give this process now, not
    what the box has -- :meth:`detect` reads FREE VRAM so another tenant's
    allocation is already deducted.  ``host_bytes`` is the machine's RAM;
    ``host_available_bytes`` is the OS/cgroup headroom. With no reading,
    retain the conservative all-pinned contract of a total-only declaration.
    A measured mixed store may fill the physical budget with pageable data.
    """

    vram_bytes: int
    host_bytes: int
    name: str = "unknown"
    vram_headroom: float = VRAM_HEADROOM
    pinned_fraction: float = PINNED_FRACTION
    host_source: str = "explicit"
    #: ``(pinned_fraction it was read for, words)`` from ``host_limit``.
    host_room: tuple[float, str] | None = None
    device_profile: object | None = None
    transfer_rates: TransferRates | None = None
    probe_device: int | None = None
    #: The free memory as it was read, or a configured limit under it, where ``vram_bytes`` is already less the margin
    #: for other programs (streaming.decide). For a price that is measured whole.
    vram_free_bytes: int | None = None
    host_available_bytes: int | None = None
    host_limit_bytes: int | None = None
    pin_ceiling_bytes: int | None = None
    pageable_store: bool = True
    # A declaration made by replacing a probed machine's host capacity
    # describes another computer. Its available bytes are not this one's.
    host_probe: tuple[int, str] | None = None
    #: The card's whole memory where :meth:`detect` read it: a run that misses a little is told against it.
    vram_total_bytes: int | None = None
    #: The free memory beside this program's own CUDA context, where ``vram_bytes`` is a reading of a card.
    #: ``vram_bytes`` is what was free before that context, because every price holds it.
    vram_beside_context_bytes: int | None = None

    def with_vram(self, vram_bytes: int) -> "Machine":
        """This card with more or less free memory: both figures of a reading move by the same amount.

        A budget someone sets is no other reading; it replaces ``vram_bytes`` alone and may lie between the two.

        THE BREAKAGE: a nest that moves adds the 3 GiB it gives back itself. Added to one figure only, a nest of 8,424 MiB
        with 8,624 left went on in tiles.
        """
        from dataclasses import replace
        beside = self.vram_beside_context_bytes
        return replace(self, vram_bytes=int(vram_bytes), vram_beside_context_bytes=None if beside is None else max(
            0, beside + int(vram_bytes) - int(self.vram_bytes)))

    @property
    def vram_budget_bytes(self) -> int:
        return int(self.vram_bytes * (1.0 - self.vram_headroom))

    def __post_init__(self):
        # A replacement with another target must not reuse a measured
        # fraction or its explanatory text from this host.
        if (self.host_room is not None and self.host_probe is not None
                and self.host_probe != (self.host_bytes, self.host_source)):
            if self.pinned_fraction == self.host_room[0]:
                object.__setattr__(self, "pinned_fraction", PINNED_FRACTION)
            object.__setattr__(self, "host_room", None)

    @property
    def phase_room(self):
        if (self.host_available_bytes is None or
                self.host_probe not in (None, (self.host_bytes, self.host_source))):
            return None
        from .hostroom import host_room
        return host_room(total_bytes=self.host_bytes,
                         available_bytes=self.host_available_bytes,
                         budget_bytes=self.host_limit_bytes,
                         pin_ceiling_bytes=self.pin_ceiling_bytes,
                         pinned_fraction=self.pinned_fraction)

    @property
    def pinned_budget_bytes(self) -> int:
        room = self.phase_room
        if room is None:
            return int(self.host_bytes * self.pinned_fraction)
        return room.pin_budget_bytes

    @property
    def host_budget_bytes(self) -> int:
        room = self.phase_room
        if room is None or not self.pageable_store:
            return self.pinned_budget_bytes
        return room.budget_bytes

    def host_refusal(self, nbytes: float) -> str | None:
        """Name the binding physical budget on a measured target."""
        room = self.phase_room
        if room is None or not self.pageable_store:
            return None
        from math import ceil
        return room.refusal(forecast_bytes=ceil(nbytes))

    @property
    def host_words(self) -> str:
        """Where the host budget comes from, for a refusal."""
        if self.host_room is not None and self.host_room[0] == self.pinned_fraction:
            return self.host_room[1]
        return (f"{self.pinned_fraction:.0%} of {self.host_bytes / GIB:.1f} GiB, "
                f"from {self.host_source}")

    def computer_for(self, pinned_bytes: float) -> int:
        """The smallest memory of a computer like this one that holds this much:
        of the same kind when its limit was read here, by the same share when it
        was described by its size alone."""
        if self.host_room is not None and self.host_room[0] == self.pinned_fraction:
            from tilestream.host_limit import memory_for
            return memory_for(pinned_bytes)
        return int(float(pinned_bytes) / self.pinned_fraction)

    @classmethod
    def detect(cls, *, host_bytes: int | None = None, device: int = 0,
               use_free_vram: bool = True) -> "Machine":
        """Read the machine, refusing to guess where guessing is unsafe.

        VRAM comes from ``cudaMemGetInfo`` capped by device-wide NVML free
        when readable: FREE by default, because a card with a desktop or
        another tenant on it does not have its total to give.  Host RAM comes from the cgroup limit and ``MemTotal``,
        whichever is smaller -- ``/proc/meminfo`` inside a container reports
        the HOST's memory (MEASURED: 503 GiB reported against a 241.7 GiB
        cgroup limit), and a pinned store sized from that number is a plan to
        be OOM-killed.  Containerised with no cgroup limit to read, this
        raises rather than inventing a number.
        """
        import cupy as cp

        selected_device = cp.cuda.Device(device)
        if use_free_vram:
            # Share check's machine-wide cap: on WDDM CUDA may count memory
            # obtainable only by evicting another process. PCI identity keeps
            # CUDA-visible device ordering from selecting a different NVML GPU.
            # The one reading every "free on the card" line uses, so the
            # forecast's stream-init line cannot print a second figure.
            from gpuwm.core.preflight import device_free_and_total_bytes
            free, total = device_free_and_total_bytes(device)
        else:
            with selected_device:
                free, total = cp.cuda.runtime.memGetInfo()
        props = cp.cuda.runtime.getDeviceProperties(device)
        name = props["name"].decode() if isinstance(props["name"], bytes) \
            else str(props["name"])
        profile = None
        if "multiProcessorCount" in props and "maxThreadsPerMultiProcessor" in props:
            from gpuwm.core.preflight import (
                DeviceLocalMemoryProfile, read_compile_platform)
            with selected_device:
                stack_limit = int(cp.cuda.runtime.deviceGetLimit(0))
                # Use the same architecture and compiler identity as the
                # resident preflight. An unresolved build retains the
                # cross-platform bound, including the deep NSSL frame.
                platform = (None if getattr(cp.cuda.runtime, "is_hip", False)
                            else read_compile_platform())
            profile = DeviceLocalMemoryProfile(
                name, int(props["multiProcessorCount"]),
                int(props["maxThreadsPerMultiProcessor"]),
                stack_limit, compile_platform=platform)

        beside = None
        if use_free_vram:
            beside = int(free)
            if profile is not None:
                free = profile.free_before_own_context(beside, total)

        source = "explicit"
        read_here = host_bytes is None
        if host_bytes is None:
            limit = _cgroup_memory_limit()
            meminfo = _host_memtotal()
            memsource = _memtotal_source()
            if limit is not None and meminfo is not None:
                host_bytes = min(limit, meminfo)
                source = ("cgroup limit" if limit <= meminfo else memsource)
            elif limit is not None:
                host_bytes, source = limit, "cgroup limit"
            elif meminfo is not None and not _in_container():
                host_bytes, source = meminfo, memsource
            elif meminfo is not None:
                raise CannotPlan(
                    "containerised with no cgroup memory limit to read, so "
                    f"{memsource} describes the HOST and not this container "
                    "-- pass host_bytes= explicitly rather than letting a "
                    "pinned store be sized from someone else's RAM",
                    "host")
            else:
                # NOT the container case: nothing readable answered at all.
                # Saying "containerised" here was wrong on every Windows box
                # -- where the only unreadable source was procfs, which that
                # OS does not have -- and the wrong word sent the reader
                # looking for a container that was not there.
                raise CannotPlan(
                    f"no host-memory source on this platform ({sys.platform}): "
                    f"{memsource} could not be read and no cgroup limit is "
                    "published -- pass host_bytes= explicitly rather than "
                    "letting a pinned store be sized from a guess",
                    "host")
        available = pin_limit = None
        if source != "explicit":
            from . import hoststore
            available = _host_memavailable()
            headroom = _cgroup_memory_headroom()
            if available is not None and headroom is not None:
                available = min(available, headroom)
            if hoststore.pinned_ceiling_source() == "measured":
                pin_limit = hoststore.pinned_ceiling_bytes()
        fraction, room = (measured_host_share(int(host_bytes), available)
                          if read_here else (PINNED_FRACTION, None))
        from gpuwm.core.preflight import leased_on_card
        return cls(vram_bytes=leased_on_card(free, device) if use_free_vram else int(total),
                   host_bytes=int(host_bytes), name=name, host_source=source,
                   host_available_bytes=available, pin_ceiling_bytes=pin_limit,
                   host_probe=(int(host_bytes), source) if available is not None else None,
                   device_profile=profile, probe_device=device,
                   pinned_fraction=fraction, host_room=room,
                   vram_total_bytes=int(total), vram_beside_context_bytes=beside)


def this_host_share(total_bytes: int) -> tuple[float, tuple[float, str] | None]:
    """``Machine``'s ``pinned_fraction`` and ``host_room`` for THIS computer:
    ``host_limit``'s answer, the one the store asks before it allocates."""
    return measured_host_share(total_bytes, None)


def measured_host_share(total_bytes, available_bytes):
    """Use one physical memory reading for both admission and the pin budget."""
    from tilestream.host_limit import host_limit

    memory = None if available_bytes is None else dict(total=total_bytes, available=available_bytes)
    try:
        limit = host_limit(memory=memory)
    except Exception:                       # noqa: BLE001 - nothing readable
        return PINNED_FRACTION, None
    if total_bytes <= 0 or limit.half_wall:
        return PINNED_FRACTION, (PINNED_FRACTION, limit.words)
    fraction = limit.budget_bytes / total_bytes
    return fraction, (fraction, limit.words)


def _windows_memory_status() -> tuple[int, int] | None:
    """This Windows box's physical RAM, via ``GlobalMemoryStatusEx``.

    The Win32 equivalent of ``MemTotal``, and the reason it is needed here:
    Windows has no ``/proc``, so the procfs read below finds nothing and a
    planner that treated "no procfs" as "unknowable" refused every streamed
    run on the platform.  ``ullTotalPhys`` is physical RAM exactly as
    ``MemTotal`` is, so the 47% pinning fraction applies to it unchanged.
    """
    import ctypes

    class _MemoryStatusEx(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

    status = _MemoryStatusEx()
    status.dwLength = ctypes.sizeof(_MemoryStatusEx)
    try:
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(
                ctypes.byref(status)):
            return None
    except (AttributeError, OSError):
        # No windll (non-Windows), or the call was refused.  Answering None
        # keeps the "refuse rather than guess" contract intact.
        return None
    total, available = int(status.ullTotalPhys), int(status.ullAvailPhys)
    return (total, available) if total > 0 and 0 <= available <= total else None


def _windows_memtotal() -> int | None:
    status = _windows_memory_status()
    return None if status is None else status[0]


def _host_memavailable() -> int | None:
    """Available physical RAM from the OS, excluding swap/pagefile capacity."""
    if sys.platform == "win32":
        status = _windows_memory_status()
        return None if status is None else status[1]
    try:
        with open(_PROC_MEMINFO, "r", encoding="ascii") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    available = int(line.split()[1]) * 1024
                    return available if available >= 0 else None
    except (OSError, ValueError, IndexError):
        pass
    return None


def _host_memtotal() -> int | None:
    """This box's physical RAM, from whichever source this OS has.

    Windows first, because on Windows the procfs read below cannot succeed
    and its failure is not evidence of anything.  Everywhere else this is
    ``/proc/meminfo``'s ``MemTotal``, unchanged.
    """
    if sys.platform == "win32":
        return _windows_memtotal()
    try:
        with open(_PROC_MEMINFO, "r", encoding="ascii") as handle:
            for line in handle:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        return None
    return None


def _memtotal_source() -> str:
    """What :func:`_host_memtotal` read, named for a receipt."""
    return ("GlobalMemoryStatusEx ullTotalPhys" if sys.platform == "win32"
            else "/proc/meminfo MemTotal")


# --------------------------------------------------------------------------
# geometry
# --------------------------------------------------------------------------

def _nssl_window_profile(cfg):
    """Measured NSSL two-moment, MYNN and RUC configuration family."""
    return (getattr(cfg, "mp_physics", None) == 18 and cfg.bl_pbl_physics == 5
            and cfg.sf_sfclay_physics == 5 and cfg.sf_surface_physics == 3
            and not cfg.cu_physics and cfg.nz <= 64)


def _balanced_axes(n, halo, band, limit):
    """Only public tile sizes whose count round-trips through plan_tiles."""
    for count in range(1, min(limit, (n - 2 * halo) // band) + 1):
        tile = -(-n // count)
        if -(-n // tile) == count:
            yield tile, count, _spec.balanced_window(n, count, halo)


#: How many windows the search by expected time looks at first, and then, as far as they could still win.
WINDOWS, MANY_WINDOWS = (2, 32), (33, 1024)


def _window_shapes(cfg, halo, max_redundancy, align_writeback=False, counts=WINDOWS):
    """Clamped edges only. Keep the entire dependency cone at every seam. ``counts``: the fewest and the most windows.

    On a balanced axis the first internal window begins at
    floor((n - 2 * halo) / count). The same bound at the other end
    keeps the unowned forcing band out of the step. Never shrink a halo
    to win a memory or time comparison.
    """
    nx, ny = int(cfg.nx), int(cfg.ny)
    band = max(1, edge_band(cfg, halo))
    # Bound the extra search. The general host-store planner remains available
    # when this many windows cannot hold a device or host candidate.
    fewest, most = counts
    for tx, ax, wx in _balanced_axes(nx, halo, band, most):
        if align_writeback:
            # Rounding an interior cut can move it eight cells toward
            # either forced margin. Keep those margins entirely owned.
            if ax > 1 and (nx - 2 * halo) // ax < max(32, band + 8):
                continue
            wx = _spec.aligned_window_x(nx, ax, halo)
        for ty, ay, wy in _balanced_axes(ny, halo, band, most // ax):
            count = ax * ay
            if count < fewest:
                continue
            red = count * wx * wy / (nx * ny)
            if max_redundancy is False or red <= max_redundancy:
                yield tx, ty, ax, ay, wx, wy, halo, red


def _fewest_rows(layouts, holds, may_win=lambda buffers, shape: True):
    """Of ``layouts``, ``(buffers, shape)``, with as many buffers and columns the one with the fewest rows ``holds`` says yes
    to, and one row more, as far as they ``may_win``.

    Hundreds of layouts have more than 32 windows and every price takes milliseconds. More rows hold less and take longer,
    so the first number that fits is found by halving, below the first that is too slow whatever it holds.
    """
    alike: dict[tuple[int, int], list] = {}
    for buffers, shape in layouts:
        alike.setdefault((buffers, shape[2]), []).append(shape)
    for (buffers, _), same in alike.items():
        same = sorted((shape for shape in same if may_win(buffers, shape)), key=lambda shape: shape[3])
        low, high = 0, len(same)
        while low < high:
            middle = (low + high) // 2
            low, high = (low, middle) if holds(buffers, same[middle]) else (middle + 1, high)
        yield from ((buffers, shape) for shape in same[low:low + 2])


def smallest_legal_window(cfg, halo, *, balanced, aligned=False, limit=False):
    """(x, y) cells and (columns, rows) of the smallest compute window the searches offer.

    For every sentence that names one. ``balanced``: the balanced searches (:func:`_window_shapes`) are asked for this
    footprint as well. They give the edge windows the outer margins, so their windows can be narrower than those of
    equal tiles, whose counts come back as None.
    """
    band = edge_band(cfg, halo)
    px, py = is_periodic_x(cfg), is_periodic_y(cfg)
    equal = (_smallest_legal_tile(int(cfg.nx), halo, px, band, 16 if aligned else 1) + 2 * halo,
             _smallest_legal_tile(int(cfg.ny), halo, py, band) + 2 * halo)
    offered = [(equal, None)]
    if balanced and not (px or py):
        offered += [((wx, wy), (ax, ay)) for _, _, ax, ay, wx, wy, _, _ in _window_shapes(cfg, halo, limit, aligned)]
    return min(offered, key=lambda row: (row[0][0] * row[0][1], row[0]))


def _host_tile_specs(cfg, tx, ty, halo, aligned):
    return _spec.plan_tiles(cfg.nx, cfg.ny, tx, ty, halo, False,
                            balance_edges=True, align_writeback=aligned)


def _nssl_compute_ms(wx, wy, nz, count, device_copy=673.):
    # Nsight 300m-storms over 551,730 columns of 49 levels: the
    # interval union of kernels (500.96 ms) and CUDA graphs (35.93 ms)
    # is 531.14 ms. A portion runs in 32x8 blocks (flux_div_scalar_shfl
    # and staggered variants) even on partial blocks. 35 scalar calls
    # per window took 34.71 ms over 5x166x630 vs 31.46 over 6x255x331.
    # Charge inactive lanes on this part of the step, and a fixed issue
    # cost per window for launches and host-side checks. On 300m-storms,
    # (659.28 ms wall - 489.4 compute - 68.45 transfers) / 6 = 16.9 ms.
    blocks = -(-wx // 32) * -(-wy // 8)
    columns = 0.80 * wx * wy + 0.20 * blocks * 256
    # The 8 MiB local copy measured 673 GB/s. Use it as a bandwidth
    # proxy for the array sweeps. Issue overhead stays on the CPU.
    return count * (columns * nz * 531.14 / (551730 * 49) * (673. / device_copy)
                    + 17.0)


def _nssl_device_ms(shape, cfg, store_bytes, device_copy=673.):
    """Work plus device gathers, scatters and old-state ring copies."""
    _, _, ax, ay, wx, wy, _, _ = shape
    return _nssl_compute_ms(wx, wy, cfg.nz, ax * ay, device_copy) + _device_copies_ms(shape, cfg, store_bytes, device_copy)


def _device_copies_ms(shape, cfg, store_bytes, device_copy=673.):
    """One step's copies between the windows and a store on the card."""
    _, _, ax, ay, _, _, halo, red = shape
    # On the 3.35 GB synthetic inventory, 3x2 achieved 341 GB/s in
    # and 252 GB/s out. Ring copies (including issue time) cost 9.55
    # ms for 7% of that store. The two directions run on one buffer.
    ring = (ax - 1) * halo / cfg.nx + (ay - 1) * halo / cfg.ny
    transport = store_bytes / 1e6 * (red / 341. + 1 / 252. + ring / 25.)
    return transport * (673. / device_copy)


def device_window_price(fp, windows):
    """Account for the backing arrays retained outside the work window."""
    from tilestream import device_window

    terms = device_window.price(fp, windows)
    if not _nssl_window_profile(fp.prepared_memory.cfg):
        return terms
    # Before the standalone scratch reuse, five 166x630 windows measured
    # 15,169 MiB high water on 300m-storms. The inventory predicted 13,600
    # of which 5,429 MiB was the work window. Retain the measured miss
    # (1,569 / 5,429 rounded up) even when scratch reuse is active. The
    # build has a separate 5% residual (11.71 GB held vs 11.17 priced).
    # Neither reserve is multiplied by the number of windows.
    extra = (29 * terms["window_bytes"] + 99) // 100
    terms["retained_margin_bytes"] = extra
    terms["sweep_bytes"] += extra
    terms["build_bytes"] += (terms["build_bytes"] + 19) // 20
    terms["vram_bytes"] = max(terms["build_bytes"], terms["sweep_bytes"])
    return terms


def balanced_device_plan(cfg, options, machine, fp, halo):
    """Price the cheapest shape first, then prove it fits on this card."""
    budget = budget_for(machine, fp)
    if not fp.prepared_memory or not fp.prepared_memory.snapshot_road:
        return None
    if not _nssl_window_profile(cfg):
        from tilestream import device_window
        plan = device_window.choose(cfg, options, machine, fp, halo)
        return plan
    limit = options.max_redundancy
    if limit is None:
        limit = MAX_REDUNDANCY
    shapes = _window_shapes(cfg, halo, limit)

    store_bytes = fp.store_bytes(cfg.nx * cfg.ny * cfg.nz)

    rates = _transfer_rates(machine, cfg.nx, halo, fp.align_writeback)

    def score(shape):
        return _nssl_device_ms(shape, cfg, store_bytes, rates.device_copy)

    for tx, ty, ax, ay, wx, wy, h, red in sorted(shapes, key=score):
        specs = _spec.plan_tiles(cfg.nx, cfg.ny, tx, ty, h,
                                 False, balance_edges=True)
        terms = device_window_price(fp, specs)
        if terms["build_bytes"] > budget:
            return None
        if terms["vram_bytes"] <= budget:
            terms["predicted_ms"] = score((tx, ty, ax, ay, wx, wy, h, red))
            return tx, ty, ax * ay, red, budget, terms
    return None


@dataclass(frozen=True)
class TransferRates:
    """Pinned copy rates in decimal GB/s and measured simultaneous throughput."""

    h2d: float
    d2h: float
    h2d_pitch: float
    d2h_pitch: float
    h2d_seam: float
    d2h_seam: float
    duplex: float
    device_copy: float = 673.

    def __post_init__(self):
        import math
        if not all(math.isfinite(v) and v > 0 for v in vars(self).values()):
            raise ValueError("transfer rates must be finite and positive")


#: The probe keeps the card and the link at work until no copy has become faster for the first time span, at most the
#: second. Where the last round then reads less than PROBE_AGREES of the best, somebody else holds the link: once more.
PROBE_SETTLED_SECONDS, PROBE_WARM_SECONDS, PROBE_AGREES = 0.3, 1.5, 0.8

#: The solve times below were fitted beside a copy rate of 673 GB/s on an RTX 5070 Ti, which reads 889 once its clocks have settled.
SETTLED_COPY = 673. / 889.


@lru_cache(maxsize=8)
def _probe_rates(device: int, nx: int, halo: int, padded: bool = False) -> TransferRates:
    """The best rates read so far on this card in its slot, this start's reading among them (tilestream.link_rates)."""
    from tilestream import link_rates

    reading = vars(_read_rates(device, nx, halo, padded))    # First: a refused reading asks nothing more of the card.
    return TransferRates(**link_rates.best(link_rates.name_of(device, nx, halo, padded), reading))


def _read_rates(device: int, nx: int, halo: int, padded: bool = False) -> TransferRates:
    """Calibrate once per row pitch and device, with no CuPy pool growth: the best of five copies each way, so that other
    programs on the bus change a plan as little as they can. ``padded`` is a store whose rows end on 128 bytes.

    Use two independent pinned stores for the duplex trial. A read and a
    write of the same host allocation would race. No probe runs for a
    declared machine or a resident/strict/legacy decision.
    """
    import ctypes
    import time
    import cupy as cp

    with cp.cuda.Device(device):
        rt = cp.cuda.runtime
        size = 8 * MIB
        try:
            src, dst = cp.cuda.PinnedMemory(size), cp.cuda.PinnedMemory(size)
        except Exception as exc:
            from gpuwm.io.checkpoint_staging import allocation_refused, warn_fallback
            if not allocation_refused(exc, cp):
                raise
            warn_fallback("Could not lock memory for the transfer probe. "
                          "Estimated speeds may choose slower tiles.")
            # _transfer_rates already uses conservative rates on MemoryError.
            raise MemoryError from exc
        out, inp = cp.cuda.Memory(size), cp.cuda.Memory(size)
        s, t = cp.cuda.Stream(non_blocking=True), cp.cuda.Stream(non_blocking=True)
        ctypes.memset(src.ptr, 0, size)
        rt.memsetAsync(inp.ptr, 0, size, t.ptr)
        t.synchronize()

        def on_card(copies):
            begun = time.perf_counter_ns()
            for _ in range(copies):
                rt.memcpyAsync(out.ptr, inp.ptr, size, rt.memcpyDeviceToDevice, s.ptr)
            s.synchronize()
            return time.perf_counter_ns() - begun

        # An idle card answers at its resting clocks: the same copy read 50 GB/s there and 740 at work, and a plan
        # weighed with that took other windows. Its memory clock rises in steps, so watch the copy itself.
        start = settled = time.perf_counter()
        best = on_card(1)
        while (now := time.perf_counter()) - settled < PROBE_SETTLED_SECONDS and now - start < PROBE_WARM_SECONDS:
            on_card(64)
            took = min(on_card(1) for _ in range(3))
            if took < .97 * best:
                settled = time.perf_counter()
            best = min(best, took)

        def measure(width, upload, download):
            height = size // row
            start = time.perf_counter_ns()
            if upload:
                rt.memcpy2DAsync(out.ptr, width, src.ptr, row, width,
                                 height, rt.memcpyHostToDevice, s.ptr)
            if download:
                rt.memcpy2DAsync(dst.ptr, row, inp.ptr, width, width,
                                 height, rt.memcpyDeviceToHost, t.ptr)
            s.synchronize()
            t.synchronize()
            return width * height * (upload + download) / (time.perf_counter_ns() - start)

        # The actual row pitch matters even at full width: an odd
        # 699-float row measured 12.6 GB/s against 38.6 GB/s at 512.
        # Whole rows of 434 floats in padded rows go up at 48 GB/s, end to end at 6.4 (RTX 5070 Ti).
        pitch = min(size - 128, nx * 4)
        row = -(-pitch // 128) * 128 if padded else pitch
        cases = [(w, up, not up) for w in
                 (pitch, pitch // 2 // 4 * 4, min(pitch, halo * 4))
                 for up in (True, False)] + [(pitch, True, True)]
        rates, readings = settled_rates(lambda: [measure(*case) for case in cases], time.perf_counter)
        if len(readings) > 1:
            _PROBE_NOTES[device] = "copy rates read again, GB/s: " + "; ".join(
                " ".join(f"{v:.1f}" for v in reading) for reading in readings)
        return TransferRates(*rates, SETTLED_COPY * size / min(best, *(on_card(1) for _ in range(5))))


#: What the start line says of a probe that had to read twice, by device.
_PROBE_NOTES: dict = {}


def settled_rates(measure, clock):
    """``(rates, readings)``: the highest of many short rounds of ``measure``, and that of each reading.

    A link does not get faster than it is, so the best of its rounds is its rate. An idle PCIe link rests at an older
    generation and climbs while it works: the same copy read 2.3, 11, 30 and 48 GB/s within minutes on one RTX 5070 Ti.
    """
    rates, readings = None, []
    for _ in range(2):
        start = settled = clock()
        best = measure()
        last = best
        while (now := clock()) - settled < PROBE_SETTLED_SECONDS and now - start < PROBE_WARM_SECONDS:
            rounds = [measure() for _ in range(5)]
            last = [max(values) for values in zip(*rounds)]
            if any(new > 1.03 * old for new, old in zip(last, best)):
                settled = clock()
            best = [max(pair) for pair in zip(best, last)]
        readings.append(best)
        rates = best if rates is None else [max(pair) for pair in zip(rates, best)]
        # The five that weigh the windows. The seams' narrow copies scatter by themselves.
        if all(last[n] >= PROBE_AGREES * rates[n] for n in (0, 1, 2, 3, 6)):
            break
    return rates, readings


def _transfer_rates(machine, nx, halo, padded=False):
    if getattr(machine, "transfer_rates", None) is not None:
        return machine.transfer_rates
    if getattr(machine, "probe_device", None) is not None:
        try:
            return _probe_rates(machine.probe_device, nx, halo, padded)
        except (RuntimeError, MemoryError, OSError):
            # Unavailable pinned memory must never make a plan optimistic.
            pass
    # CPU-only review. Match the 8 MiB calibration medians for whole
    # 699-float rows and 512-float rows respectively. The live decision
    # always uses its own pitch, independent of these estimates. Whole
    # rows leave at full speed only where they end on 128 bytes.
    if nx % 32 and padded:
        return TransferRates(50.3, 26., 49., 22., 20., 4.5, 44.)
    if nx % 32:
        return TransferRates(11.95, 37.23, 36.81, 32.47, 5.96, 4.93, 18.01)
    return TransferRates(38.61, 40.01, 36.58, 35.75, 7.09, 6.44, 41.37)


def _nssl_host_ms(shape, nz, nbuffers, store_bytes, rates):
    tx, ty, ax, ay, wx, wy, h, red = shape
    count = ax * ay
    compute = _nssl_compute_ms(wx, wy, nz, count, rates.device_copy)
    # A strip reads whole rows. Pitched rectangles skip the unused part of
    # each row. Prefetch fences the immediate neighbour, avoiding its round
    # trip through the old-state ring (rings.build_ring_plan).
    read = rates.h2d if ax == 1 else rates.h2d_pitch
    write = rates.d2h if ax == 1 else rates.d2h_pitch
    scale = store_bytes / 1e6
    narrow = (ax - 1) * h / (ax * tx) if nbuffers == 1 else 0.
    rows = (ay - 1) * h / (ay * ty) if nbuffers <= ax else 0.
    load = scale * ((red + rows) / read + narrow / rates.h2d_seam)
    unload = scale * ((1 + rows) / write + narrow / rates.d2h_seam)
    # The first load and last unload are exposed. With two buffers the
    # next load shares a slot with the preceding unload. A third slot
    # only helps to the extent that the link supports duplex copies.
    if nbuffers > 1:
        hidden = (count - 1) / count
        duplex = max(load, unload, (load + unload) * max(read, write) / rates.duplex)
        if nbuffers > 2:
            unload -= hidden * max(0., load + unload - duplex)
        # compute-stream scalar reads leave little compute/copy overlap
        return compute + load + unload - hidden * .05 * min(compute, load + unload)
    return compute + load + unload


def root_host_eligible(cfg, options):
    """A prepared root with a fixed halo and independent prefetch buffers."""
    if (options.resident_snapshot_bytes or options.store != "host"
            or options.write_mode != "ring" or options.pipeline != "prefetch"
            or options.nbuffers is not None or options.halo is not None
            or options.tile_nx is not None):
        return False
    exp = getattr(getattr(options, "resident_context", None), "experiment", None)
    if (exp is None or len(exp.domains) != 1 or not cfg.specified or cfg.nested
            or cfg.ifire or cfg.chem_sets
            or is_periodic_x(cfg) or is_periodic_y(cfg)):
        return False
    # The ranking needs only the ratio of solving to copying, so it serves every suite: the calibration is
    # Thompson's, and a heavier suite moves the choice further towards few windows. No change to the
    # child-specific compact device store or to strict/linearized runs.
    from gpuwm.core import regional_speed
    return (regional_speed.fast_defaults_active()
            and not regional_speed.wrf_exact_requested()
            and not regional_speed._adjoint_attached())


def fixed_edges_eligible(cfg, options):
    """A nest, or a main domain beside nests, whose windows may lie closer at the outer edges (:func:`fewest_windows`)."""
    if (options.store != "host" or options.write_mode != "ring" or options.pipeline != "prefetch"
            or options.halo is not None or options.tile_nx is not None or options.resident_snapshot_bytes
            or not (cfg.specified or cfg.nested) or cfg.ifire or cfg.chem_sets
            or is_periodic_x(cfg) or is_periodic_y(cfg)):
        return False
    from gpuwm.core import regional_speed
    return (regional_speed.fast_defaults_active()
            and not regional_speed.wrf_exact_requested()
            and not regional_speed._adjoint_attached())


def fewest_windows(cfg, options, machine, fp, halo, host_need=None):
    """The fewest equal windows of a domain with fixed edges that this card and main memory hold, or None.

    :func:`plan` gives every window a halo on both sides, and none may be wider than the domain: a nest of 180 x 180 cells
    ran in four of 126 x 126 on any card, however large. A window needs no halo at an outer edge, so two of 180 x 108 hold
    the same nest. Price, budget and halo are those of :func:`plan`. Of layouts with as many windows the one that computes
    the fewest cells is taken, and a second buffer where it fits beside the first.
    """
    from math import ceil
    from tilestream.rings import build_ring_plan

    budget = budget_for(machine, fp)
    fp = with_build_budget(fp, budget)
    if align_host_rows(cfg, options):
        fp = with_aligned_rows(fp, cfg)
    store = ceil(fp.store_bytes(int(cfg.nx) * int(cfg.ny) * int(cfg.nz)))
    if budget <= 0 or store > machine.host_budget_bytes:
        return None
    limit = MAX_REDUNDANCY if options.max_redundancy is None else options.max_redundancy
    asked = options.nbuffers
    shapes = sorted(_window_shapes(cfg, halo, limit, fp.align_writeback), key=lambda s: (s[2] * s[3], s[7], s[2]))
    for tx, ty, ax, ay, wx, wy, h, red in shapes:
        for nb in ((2, 1) if asked is None else (min(int(asked), ax * ay),)):
            priced = root_window_footprint(fp) if nb == 2 else fp       # as streamed_envelope prices the same windows
            held = ceil(priced.vram_bytes(wx * wy * int(cfg.nz), nb, (wx, wy)))
            if held > budget:
                continue
            arena = build_ring_plan(_host_tile_specs(cfg, tx, ty, h, fp.align_writeback), prefetch_depth=nb - 1)
            ring = ceil(store * 1.05 * max(arena.plane_cells.values()) / (cfg.nx * cfg.ny))
            if (store + ring if host_need is None else host_need(store, ring)) > machine.host_budget_bytes:
                continue
            return dict(tile_nx=tx, tile_ny=ty, halo=h, ntiles=ax * ay, nbuffers=nb, redundancy=red,
                        resident_bytes=held, budget_bytes=budget, detail=dict(
                            balanced_window=(wx, wy), host_ring_bytes=ring, align_writeback=fp.align_writeback,
                            host_claim_bytes=store + ring))
    return None


def _root_solve_ms(shape, nz, rates):
    """Estimate the solving of one ordinary root sweep, MYNN's walk (:data:`MYNN_PIECE_MS`) left out.

    Read on an RTX 5070 Ti whose copies on the card run at 610 GB/s by :func:`_probe_rates`, 3 km HRRR suite, eleven
    layouts of 2 to 15 windows: 0.00085 to 0.00089 ms a column of 49 levels with one buffer and .00082 to .00084 with
    two, whatever the size of the window; the whole domain takes .00084.
    """
    tx, ty, ax, ay, wx, wy, halo, red = shape
    return ax * ay * wx * wy * (nz / 49) * .00087 * (610. / rates.device_copy)


#: What each window adds to a step whatever its size, ms: kernels that walk single columns take as long as their deepest
#: column, in a window as on the whole domain. Every suite has a few of them (fallout, reflectivity); Grell-Freitas and
#: the lake model are nothing else. Read on an RTX 5070 Ti at 610 GB/s: 12 km suite with both, 2 to 15 windows, 10.5 ms
#: a window beside the columns it solves; 3 km suite without them, 2 to 18 windows, about 2.
WINDOW_MS, GRELL_FREITAS_WINDOW_MS, LAKE_WINDOW_MS = 2., 7.5, 1.


def _root_window_ms(cfg, rates):
    """:data:`WINDOW_MS` of ``cfg``'s suite, for the card ``rates`` were read on."""
    return (WINDOW_MS + GRELL_FREITAS_WINDOW_MS * (int(cfg.cu_physics) == 3)
            + LAKE_WINDOW_MS * bool(cfg.sf_lake_physics)) * (610. / rates.device_copy)


#: What two windows solved side by side take of the time they take one after the other (the readings above).
SIDE_BY_SIDE = .98
#: The part of a step's copies that no kernel hides with two buffers: at least this share, 20 to 27 ms of 470 to 510 with
#: 6, 8 and 15 windows, and more where few windows leave nothing to hide them behind, 15 of 100 with two.
OPEN_COPIES, OPEN_COPIES_OF_ONE = .045, .3


def _root_host_ms(shape, nz, buffers, up, down, rates, on_card=0, lost=0., window=0.):
    """Estimate one ordinary root sweep, with copy/solve overlap.

    ``up`` and ``down`` are the bytes a step sends each way, ``on_card`` those
    it copies between the windows and a home on the card, ``lost`` what
    MYNN's walk leaves empty in a window (:func:`mynn_walks`), ``window``
    what each window adds (:func:`_root_window_ms`).
    """
    tx, ty, ax, ay, wx, wy, halo, red = shape
    solve = on_card / 1e6 / rates.device_copy + ax * ay * window + _root_solve_ms(shape, nz, rates)
    read = up / 1e6 / (rates.h2d if ax == 1 else rates.h2d_pitch)
    write = down / 1e6 / (rates.d2h if ax == 1 else rates.d2h_pitch)
    empty = ax * ay * lost * MYNN_PIECE_MS[min(buffers, 2)]
    if buffers == 1:
        return solve + empty + read + write
    solve = SIDE_BY_SIDE * solve + empty
    # The two directions run beside each other as far as the link carries both.
    traffic = max(read, write, (up + down) / 1e6 / rates.duplex)
    return max(solve, traffic) + max(OPEN_COPIES, OPEN_COPIES_OF_ONE / (ax * ay)) * min(solve, traffic)


#: Card memory a home of the busiest carriers leaves free beside a price that is no measured peak. One that is lies
#: above the peak by itself: 12 km default at 10 GiB, 9,728 MiB with the home against 9,048 held.  A main domain's
#: price is a read peak where the blocks of its suite were read by name (:func:`gpuwm.core.root_tile_price.listed`).
#: Two others ended in their first radiation call, 175 and 484 MiB short (450 x 369 x 49 at 9 GiB, cumulus 3 and mp 28).
CARD_HOME_MARGIN = 512 * MIB


def busy_fields(cfg):
    """What :func:`fill_room` keeps on the card of a domain, counted once: carriers, which never move, geography."""
    from math import prod
    geography = 4 * (sum(map(prod, _store_shapes(cfg))) - sum(map(prod, _store_shapes(cfg, geography=False))))
    return dict(shapes=card_home.carrier_shapes(cfg), never=card_home.moves(cfg), geography_bytes=geography)


def root_window_footprint(fp):
    """Spend the whole budget where the price is a measured peak."""
    from dataclasses import replace

    model = fp.prepared_memory
    if getattr(model, "root_route", False):
        # Priced at the highest reading of whole forecasts (gpuwm.core.root_tile_price).
        return replace(fp, host_window_high_water=True)
    return fp


def with_edge_way(fp, way):
    """``fp`` with the windows' edge data kept the given way (gpuwm.core.edge_store)."""
    from dataclasses import replace

    model = getattr(fp, "prepared_memory", None)
    if model is None or model.edge_way == way:
        return fp
    return replace(fp, prepared_memory=replace(model, edge_way=way))


#: What a piece of MYNN's walk that leaves processors of the card empty loses, one buffer and two side by side, ms at no
#: columns at all; nothing is lost from :data:`MYNN_FILL_COLUMNS` a processor on, half of that with two buffers. Read on
#: an RTX 5070 Ti (70 processors), 3 km HRRR suite, 480 x 416 in two windows, ordinary steps at 7,750, 15,500, 27,100 and
#: 54,200 columns a piece: 220.3, 200.5, 191.9 and 190.7 ms with one buffer. With two 193.0 and 183.3 at the first two and
#: 192.5 at 36,160: a piece that fills the whole card holds the other window's kernels up.
MYNN_PIECE_MS = {1: 1.43, 2: .72}
MYNN_FILL_COLUMNS = 430


def _processors(fp) -> int:
    profile = getattr(getattr(fp, "prepared_memory", None), "profile", None)
    return int(getattr(profile, "multiprocessor_count", 0) or 70)


def mynn_walks(cfg, columns, processors=70, buffers=1):
    """``((columns at a time, loss), ...)`` for a window of ``columns``, narrowest first; the loss in :data:`MYNN_PIECE_MS`.

    Equal pieces, a whole number of warps wide, up to the one that fills the card, or its half of it beside a
    second window. ``None`` is the narrowest walk
    (resolve_mynn_tile_column_chunk). A window without MYNN, or a width somebody asked for, has that entry only.
    """
    from gpuwm.core import mynn_pbl_scratch as mynn
    if int(cfg.bl_pbl_physics) != 5:
        return ((None, 0.),)
    fill = MYNN_FILL_COLUMNS * processors / min(buffers, 2)

    def lost(pieces):
        return pieces * max(0., 1 - columns / pieces / fill) * int(cfg.nz) / 49

    least = mynn.resolve_mynn_tile_column_chunk(int(cfg.nz))
    walks = [(None, lost(-(-columns // least)))]
    if least != mynn.MYNN_PBL_COLUMN_CHUNK_MINIMUM or mynn.mynn_column_chunk_override() is not None:
        return tuple(walks)
    for pieces in (12, 10, 8, 7, 6, 5, 4, 3, 2, 1):
        width = -(-(-(-columns // pieces)) // 32) * 32
        if least < width <= mynn.MYNN_PBL_COLUMN_CHUNK_DEFAULT:
            walks.append((width, lost(pieces)))
            if width >= fill:
                break
    return tuple(walks)


def with_mynn_width(fp, width):
    """``fp`` whose buffers walk MYNN in pieces of ``width`` columns."""
    from dataclasses import replace

    model = getattr(fp, "prepared_memory", None)
    if width is None or not hasattr(model, "with_mynn_width"):
        return fp
    return replace(fp, prepared_memory=model.with_mynn_width(int(width)))


def fill_room(cfg, specs, nbuffers, price_of, budget, step_ms, edges_of, *, carriers, walks=((None, 0.),),
              margin=CARD_HOME_MARGIN, limit=float("inf"), retain_fields=True):
    """What the card memory beside a layout's windows is spent on, or None where the windows alone do not fit.

    A step is at least what it takes when nothing is moved, so the ways are asked for their price from the shortest on
    until none that is left can be taken. ``()`` where the windows fit and every way takes longer than ``limit`` ms.

    A wider walk of MYNN, the edge data and the busiest fields want the same room.  What each of them is worth depends
    on the others: where solving takes longest no copy saved makes a step shorter, and where the link does no wider walk
    does.  So every width with every way of the edge data is scored whole, with a home of busy fields in the room the
    two leave, by the caller's own ``step_ms(up, down, on_card, lost)``.  ``price_of(way, width)`` is what the running
    windows hold, ``edges_of`` the ways (:func:`gpuwm.core.edge_store.choices`), ``walks`` the widths with what each
    loses (:func:`mynn_walks`; a main domain's carry the blocks of Grell-Freitas too, :func:`gf_walks`) and ``margin``
    what a home leaves free.  The fastest is taken, and of those within one percent of it the one with the least memory:
    ``(ms, bytes with the home, edges, home, width)``.
    """
    ways = [(edges, width, lost) for width, lost in walks for edges in edges_of]
    left = sorted((step_ms(0, 0, 0, lost) + edges.step_ms, n) for n, (edges, width, lost) in enumerate(ways))
    scored, found, moved = {}, None, None
    while left and left[0][0] <= (1 + edge_store.NEAR) * min([limit, *(row[0] for row in scored.values())]):
        _, n = left.pop(0)
        edges, width, lost = ways[n]
        price = price_of(edges.way, width)
        if price > budget:
            continue
        if found is None:
            found = card_home.ledger(cfg, specs, nbuffers, **carriers)
            moved = card_home.fit(found)
        kept = card_home.fit(found, max(0, int(budget - price - margin)) if retain_fields else 0)
        ms = step_ms(moved.up_bytes - kept.up_bytes, moved.down_bytes - kept.down_bytes,
                     kept.up_bytes + kept.down_bytes, lost) + edges.step_ms
        scored[n] = ms, price + kept.vram_bytes, edges, kept, width
    if scored:
        return edge_store.pick(scored[n] for n in sorted(scored))
    return () if any(price_of(ways[n][0].way, ways[n][1]) <= budget for n in sorted(n for _, n in left)) else None


#: Layouts whose times are within this factor of the fastest count as equally fast.  The fewest windows are taken then,
#: and of those the least memory: a slightly different reading of the link seldom changes a plan.
TIED = 1.03


#: How much less time two buffers must be estimated at before the plan takes them over one with more fields kept on the
#: card: with equal estimates the one buffer was the faster in every pair read (700 x 630 and 434 x 348, 29 Dec 2026).
TWO_BUFFER_LEAD = 1.08

#: What a launch of Grell-Freitas takes longer with 1 and 2 blocks a processor instead of all three, ms for 1,000
#: columns on the 70 processors of an RTX 5070 Ti: 151,032 columns took 37.5 and 25.7 ms instead of 23.5, windows of
#: 67,545 columns 13.1 and 9.8 instead of 9.3 (29 Dec 2026).
GF_BLOCK_MS = {1: .08, 2: .013}


def gf_walks(cfg, model, columns, processors=70):
    """``((blocks a processor, ms a window), ...)`` for Grell-Freitas' columns, all of them first.

    Its launch keeps the workspace of every column in flight, 1.7 GB on an RTX 5070 Ti whatever the window's size. A
    window has it in its physics block, idle at that point of the step (gpuwm.core.gfl_lanes.work_in_block); fewer in
    flight take longer and leave memory to larger windows or to more fields on the card.
    """
    if (int(cfg.cu_physics) != 3 or getattr(cfg, "cu_gf_version", "wrf_461") != "gfl_873b414"
            or not getattr(model, "root_route", False)):
        return ((None, 0.),)
    each = columns / 1000. * 70. / processors * int(cfg.nz) / 49.
    return ((3, 0.), *((n, ms * each) for n, ms in sorted(GF_BLOCK_MS.items(), reverse=True)))


def with_gf_blocks(fp, blocks):
    """``fp`` whose buffers run ``blocks`` blocks a processor for Grell-Freitas inside their physics block."""
    from dataclasses import replace

    model = getattr(fp, "prepared_memory", None)
    if blocks is None or not hasattr(model, "with_gf_blocks"):
        return fp
    return replace(fp, prepared_memory=model.with_gf_blocks(int(blocks)))


_ANY_WINDOWS: ContextVar[bool] = ContextVar("any_fitting_windows", default=False)


@contextmanager
def any_fitting_windows():
    """Inside, :func:`balanced_root_plan` answers with the first windows that fit and not with the fastest.

    A search over domain sizes asks of each size only whether it can run.  Ranking a thousand windows for each of a
    dozen sizes took it a minute and more.  Some windows fit exactly where the fastest that fit exist.
    """
    token = _ANY_WINDOWS.set(True)
    try:
        yield
    finally:
        _ANY_WINDOWS.reset(token)


def cards_host_arena(cfg, specs, cards, nbuffers, store):
    """The shared halo and private upload bytes of this exact worker layout."""
    from math import ceil
    from tilestream.card_ring import ordered_specs
    from tilestream.hoststore import pool_rounded_bytes

    ordered, ahead = ordered_specs(specs, cards, nbuffers)
    cells = max(card_home.ring_cells(tuple(ordered), ahead).values())
    arena = ceil(1.05 * store * cells / (int(cfg.nx) * int(cfg.ny)))
    slots = 0
    if cfg.specified and nbuffers < len(specs):
        size = edge_store.window_bytes(cfg, max(s.cnx for s in specs), max(s.cny for s in specs), (2, 2))
        slots = pool_rounded_bytes(size) * min(len(specs), cards * nbuffers)
    return arena, slots


def balanced_root_plan(cfg, options, machine, fp, halo, host_need=None):
    """Rank clamped roots by time and price the winners at their real shapes.

    ``host_need(store, arena)`` is the main memory the run holds with them (gpuwm.core.streaming.root_host_need).

    THE BREAKAGE: the ranking ended at 32 windows (:data:`WINDOWS`). Behind it :func:`search` weighs equal tiles by the
    cells they compute and one flat gain for a second buffer. 1156 x 924 x 200 with Grell-Freitas took 56 tiles on a 32 GB
    card and 180 with 0.5 GiB more, 1.29 times the cells; 600 x 600 x 129 took 117 tiles at 4,000 MiB, where 72 balanced
    windows fit, and was refused at 3,500, which hold 162. Asked only where no 32 windows fit, the others left a jump
    there: 1156 x 924 x 200 in 88 windows with two buffers, and with 0.2 GiB more in 32 with one, a step 1.29 times as long.
    """
    from itertools import product
    from math import ceil

    model = fp.prepared_memory
    if not model or model.snapshot_road:
        return None
    if align_host_rows(cfg, options):
        fp = with_aligned_rows(fp, cfg, options)
    double = root_window_footprint(fp)
    store = ceil(fp.store_bytes(cfg.nx * cfg.ny * cfg.nz))
    # No ring makes it less.
    if (store if host_need is None else host_need(store, 0)) > machine.host_budget_bytes:
        return None
    limit = options.max_redundancy
    rates = _transfer_rates(machine, cfg.nx, halo, fp.align_writeback)
    # Every fitting layout is scored with what the room beside it holds: few large windows, or smaller ones and a home
    # of the busiest carriers on the card. Solving alone bounds a score from below, so the search ends early.
    window = _root_window_ms(cfg, rates)
    carriers = busy_fields(cfg)
    from gpuwm.core.root_tile_price import listed
    from tilestream.rings import seam_cells
    margin = 0 if getattr(model, "root_route", False) and listed(model) else CARD_HOME_MARGIN
    fitting, too_large = [], []
    cards = getattr(options, "stream_cards", 1)

    def rank(plan):
        """What a plan is compared by: two buffers have to win clearly, their time is estimated less closely."""
        return plan["detail"]["predicted_ms"] * (TWO_BUFFER_LEAD if plan["nbuffers"] == 2 else 1.)

    def least(nb, shape):
        """The walks of one layout, the narrowest of them, its price by the way of the edge data and the walk, the budget,
        and whether the card holds it at all."""
        wx, wy = shape[4:6]
        priced = double if nb == 2 or getattr(model, "root_route", False) else fp
        budget = budget_for(machine, priced)

        def price_of(way, walk):
            width, blocks = walk
            sized = with_gf_blocks(with_mynn_width(with_edge_way(priced, way), width), blocks)
            return ceil(sized.vram_bytes(wx * wy * cfg.nz, nb, (wx, wy)))

        # Every width of MYNN's walk with every number of blocks for Grell-Freitas.
        walks = [((width, blocks), (lost, longer)) for (width, lost), (blocks, longer) in product(
            mynn_walks(cfg, wx * wy, _processors(fp), nb), gf_walks(cfg, model, wx * wy, _processors(fp)))]
        # The narrowest walk with the fewest blocks and no edge data on the card holds least: where it does not fit no
        # way does.
        narrowest = min(walks, key=lambda walk: (walk[0][0] or 0, walk[0][1] or 0))
        return walks, narrowest, price_of, budget, price_of(edge_store.SENT, narrowest[0]) <= budget

    def in_main_memory(cells):
        """The bytes of a ring of so many cells a level, ``None`` where main memory does not hold them beside the store."""
        ring = ceil(store * 1.05 * cells / (cfg.nx * cfg.ny))
        return ring if (store + ring if host_need is None else host_need(store, ring)) <= machine.host_budget_bytes else None

    def planned(nb, shape, bound=None):
        """The plan of one layout, ``None`` where it does not fit, ranks at ``bound`` ms or more, or, without one, clearly
        behind a layout that was found."""
        tx, ty, ax, ay, wx, wy, h, red = shape
        if any(nb >= b and wx >= x and wy >= y for b, x, y in too_large):
            return None
        # The seams bound the ring from below.  THE BREAKAGE: where main memory held none of them, the exact rings of 3,389
        # layouts were worked out, 143 s, and ``gpuwm domain --tiles auto`` asks for dozens of sizes.
        if cards == 1 and in_main_memory(seam_cells(cfg.nx, cfg.ny, tx, ty, h, fp.align_writeback, nb - 1)) is None:
            return None
        walks, narrowest, price_of, budget, holds = least(nb, shape)
        if not holds:
            too_large.append((nb, wx, wy))
            return None

        # Equal compute windows: the last partial set costs a full turn on
        # its busiest worker. Keep all bounds in whole-sweep units.
        imbalance = cards * ceil(ax * ay / cards) / (ax * ay)

        def step_ms(up, down, on_card, takes):
            lost, longer = takes
            return imbalance * _root_host_ms(shape, cfg.nz, nb, up, down, rates, on_card, lost, window + longer)

        specs = _host_tile_specs(cfg, tx, ty, h, fp.align_writeback)
        ways = edge_store.choices(cfg, shape, nb, rates)
        if cards > 1:
            # A device cannot use another device's cached edge tables.
            ways = [way for way in ways if way.way == edge_store.SENT]
            ring, slots = cards_host_arena(cfg, specs, cards, nb, store)
            need = store + ring + slots if host_need is None else host_need(store, ring + slots)
            if need > machine.host_budget_bytes:
                return None
        else:
            ring = in_main_memory(max(card_home.ring_cells(tuple(specs), nb - 1).values()))
            if ring is None:
                return None
        if _ANY_WINDOWS.get():
            walks = [narrowest]
        lead = TWO_BUFFER_LEAD if nb == 2 else 1.
        behind = TIED * min(map(rank, fitting)) if fitting and bound is None else float("inf")
        found = fill_room(cfg, specs, nb, price_of, budget, step_ms, ways,
                          carriers=carriers, walks=walks, margin=margin,
                          retain_fields=cards == 1, limit=behind / lead * (1 + 1e-9))
        if not found or found[0] * lead > behind:
            return None
        ms, held, edges, kept, (width, blocks) = found
        if bound is not None and ms * lead >= bound:
            return None
        return dict(tile_nx=tx, tile_ny=ty, halo=h, ntiles=ax * ay,
                    nbuffers=nb, redundancy=red, resident_bytes=held,
                    budget_bytes=budget, detail=dict(
                        balanced_window=(wx, wy), host_ring_bytes=ring,
                        align_writeback=fp.align_writeback,
                        host_claim_bytes=store + ring,
                        transfer_rates=dict(vars(rates)), predicted_ms=ms,
                        **({"mynn_columns": width} if width else {}),
                        **({"gf_blocks": blocks} if blocks else {}),
                        **card_home.detail_of(kept),
                        **({"card_margin_bytes": margin} if margin and kept.names else {}),
                        edge_data=edges.way, forcing_bank_bytes=edges.card_bytes))

    def solving_ms(nb, shape):
        """What a layout takes at least."""
        return ((_root_solve_ms(shape, cfg.nz, rates) + shape[2] * shape[3] * window)
                * (SIDE_BY_SIDE if nb == 2 else 1))

    every, few_fit = [], None
    for counts in (WINDOWS, MANY_WINDOWS):
        # Keep the next gather in flight on each card. The general planner
        # can still use one buffer when no such balanced layout fits.
        layouts = [(nb, shape) for shape in _window_shapes(cfg, halo, MAX_REDUNDANCY if limit is None else limit,
                                                           fp.align_writeback, counts)
                   if cards == 1 or shape[2] * shape[3] >= 2 * cards
                   for nb in ((1, 2) if cards == 1 else (2,))]
        every += layouts
        if _ANY_WINDOWS.get():
            smallest_first = sorted(layouts, key=lambda row: (row[0], row[1][4] * row[1][5]))
            found = next(filter(None, (planned(nb, shape) for nb, shape in smallest_first)), None)
            if found:
                return found
            continue
        asked = layouts
        if counts != WINDOWS:
            few_fit = bool(fitting)
            most = TIED * min(map(rank, fitting), default=float("inf"))
            asked = _fewest_rows(layouts, lambda nb, shape: least(nb, shape)[-1],
                                 lambda nb, shape: solving_ms(nb, shape) * (TWO_BUFFER_LEAD if nb == 2 else 1.) <= most)
        for solving, nb, shape in sorted((solving_ms(nb, shape), nb, shape) for nb, shape in asked):
            if fitting and solving > TIED * min(map(rank, fitting)):
                break
            plan = planned(nb, shape)
            if plan:
                fitting.append(plan)
    near = TIED * min(map(rank, fitting), default=0.)
    best = min((plan for plan in fitting if rank(plan) <= near),
               key=lambda plan: (plan["ntiles"], plan["resident_bytes"]), default=None)
    if best and not few_fit:
        best["detail"]["more_windows_needed"] = True
    # The windows of this domain's last start stay while they are as good: their kernels are there.
    from tilestream import last_layout
    if best and getattr(machine, "probe_device", None) is not None:
        low = last_layout.poor_rates(machine, fp.align_writeback, (
            rates.h2d, rates.d2h, rates.h2d_pitch, rates.d2h_pitch, rates.duplex))
        said = [_PROBE_NOTES.get(machine.probe_device), low and (
            f"copies run at {low[0]:.0f} GB/s now, {low[1]:.0f} seen on this card before, so these windows are not kept")]
        if any(said):
            best["detail"]["copy_rates_note"] = "; ".join(filter(None, said))
    name = best and not (best["detail"].get("copy_rates_note") and low) and last_layout.key(cfg, options, machine, halo)
    if name:
        if cards > 1:
            name += f" over {cards} cards"
        here = {(nb, shape[0], shape[1]): (nb, shape) for nb, shape in every}
        for layout in last_layout.last(name, machine.vram_bytes):
            again = layout in here and planned(*here[layout], last_layout.KEEP * rank(best))
            if again:
                again["detail"].update({k: v for k, v in best["detail"].items()
                                        if k in ("copy_rates_note", "more_windows_needed")},
                                       windows_of_last_start=True)
                best = again
                break
        last_layout.keep(name, machine.vram_bytes, (best["nbuffers"], best["tile_nx"], best["tile_ny"]))
    return best


def least_root_memory(cfg, options, machine, fp, halo, host_need=None):
    """The least card memory :func:`balanced_root_plan` finds windows for, or None where main memory holds none.

    For the words of a refusal. They named what the domain is short of whole: 154 x 156 x 49 under 1.8 GiB was told to
    raise its limit by 0.81 GiB, and runs in tiles from 1.9. Judged as a layout is there (:func:`fill_room`): one
    buffer, its narrowest walks and the edge data where they take least, with no field kept on the card.
    """
    from dataclasses import replace
    from itertools import product
    from math import ceil

    model = fp.prepared_memory
    if not model or model.snapshot_road:
        return None
    if align_host_rows(cfg, options):
        fp = with_aligned_rows(fp, cfg, options)
    store = ceil(fp.store_bytes(cfg.nx * cfg.ny * cfg.nz))
    priced = root_window_footprint(fp) if getattr(model, "root_route", False) else fp
    limit = options.max_redundancy
    rates = _transfer_rates(machine, cfg.nx, halo, fp.align_writeback)

    def price(shape):
        wx, wy = shape[4:6]
        return min(ceil(with_gf_blocks(with_mynn_width(with_edge_way(priced, edges.way), width), blocks).vram_bytes(
            wx * wy * cfg.nz, 1, (wx, wy))) for (width, _), (blocks, _), edges in product(
                mynn_walks(cfg, wx * wy, _processors(fp), 1), gf_walks(cfg, model, wx * wy, _processors(fp)),
                edge_store.choices(cfg, shape, 1, rates)))

    def in_main_memory(shape):
        specs = _host_tile_specs(cfg, shape[0], shape[1], halo, fp.align_writeback)
        ring = ceil(store * 1.05 * max(card_home.ring_cells(tuple(specs), 0).values()) / (cfg.nx * cfg.ny))
        return (store + ring if host_need is None else host_need(store, ring)) <= machine.host_budget_bytes

    shapes = sorted((shape for counts in (WINDOWS, MANY_WINDOWS) for shape in _window_shapes(
        cfg, halo, MAX_REDUNDANCY if limit is None else limit, fp.align_writeback, counts)),
        key=lambda shape: shape[4] * shape[5])
    # A wider window of fewer cells can hold a little more than a square one: the smallest few are priced.
    fitting = [shape for shape in shapes[:12] if in_main_memory(shape)]
    if not fitting:
        return None
    need = min(map(price, fitting))
    # What the plan may spend of a card is not always all of it.
    whole = need
    while budget_for(replace(machine, vram_bytes=whole), priced) < need:
        whole += max(1 << 20, need - budget_for(replace(machine, vram_bytes=whole), priced))
    return whole


def balanced_host_plan(cfg, options, machine, fp, halo, device_ms=None):
    """Score the ring pipeline, then price only candidates that can win."""
    from math import ceil
    from tilestream.rings import build_ring_plan

    model = fp.prepared_memory
    if not model or not model.snapshot_released or options.store != "host":
        return None
    fp = host_snapshot_reserve(fp)
    if align_host_rows(cfg, options):
        fp = with_aligned_rows(fp, cfg, options)
    budget = budget_for(machine, fp)
    # A spillable build must still fit alongside its pinned store.
    fp = with_build_budget(fp, budget)
    store = fp.store_bytes(cfg.nx * cfg.ny * cfg.nz)
    spill = fp.released_child.build_host_bytes()
    if (store + spill > machine.host_budget_bytes
            or spill > machine.pinned_budget_bytes):
        return None
    limit = options.max_redundancy
    if limit is None:
        limit = MAX_REDUNDANCY
    rates = _transfer_rates(machine, cfg.nx, halo, fp.align_writeback)
    choices = []
    for shape in _window_shapes(cfg, halo, limit, fp.align_writeback):
        tx, ty, ax, ay, wx, wy, h, red = shape
        for nb in range(1, min(ax * ay, 3) + 1):
            ms = _nssl_host_ms(shape, cfg.nz, nb, store, rates)
            for edges in edge_store.choices(cfg, shape, nb, rates):
                if device_ms is None or ms + edges.step_ms < device_ms:
                    choices.append((ms + edges.step_ms, nb, shape, edges.card_bytes, edges.way))
    for ms, nb, (tx, ty, ax, ay, wx, wy, h, red), _, way in sorted(choices):
        actual = with_child_window_count(fp, ax * ay, way=way, edges=(2 * ay, 2 * ax))
        price = ceil(actual.vram_bytes(wx * wy * cfg.nz, nb, (wx, wy)))
        if price > budget:
            continue
        specs = _host_tile_specs(cfg, tx, ty, h, fp.align_writeback)
        arena = build_ring_plan(specs, prefetch_depth=nb - 1)
        ring = ceil(store * max(arena.plane_cells.values()) / (cfg.nx * cfg.ny))
        if store + ring <= machine.host_budget_bytes:
            return dict(tile_nx=tx, tile_ny=ty, halo=h, ntiles=ax * ay,
                        nbuffers=nb, redundancy=red, resident_bytes=price,
                        budget_bytes=budget, detail=dict(
                            balanced_window=(wx, wy), host_ring_bytes=ring,
                            align_writeback=fp.align_writeback,
                            edge_data=way,
                            forcing_bank_bytes=actual.prepared_memory.forcing_bank_bytes(wx, wy, nb),
                            host_claim_bytes=int(store) + max(
                                ring, fp.released_child.build_host_bytes()),
                            transfer_rates=dict(vars(rates)), predicted_ms=ms))
    return None


def _count_and_halo(shape):
    _, _, ax, ay, _, _, _, redundancy = shape
    return ax * ay, redundancy


def compact_forcing():
    from gpuwm.core import regional_speed
    from gpuwm.wrf_exact import ENABLED
    return (not ENABLED and regional_speed.fast_defaults_active()
            and not regional_speed._adjoint_attached())


def with_child_window_count(fp, count, *, way=None, edges=None):
    """Use the same size of the edge data for planning, pins and receipts."""
    from dataclasses import replace

    model = getattr(fp, "prepared_memory", None)
    if count is None or not getattr(model, "snapshot_released", False):
        return fp
    return replace(fp, prepared_memory=replace(
        model, offline_tiles=int(count), edge_way=way or edge_store.DEFAULT,
        forcing_edges=edges if compact_forcing() else None))


#: A severe nest in windows, ms: one column of 49 levels beside a copy rate of 610 GB/s on the card, a window whatever its
#: size, and the windows' worth of the shorter of solving and copying that two buffers cannot hide.  The whole nest is
#: among the readings, so one window over all of it takes the time of the whole nest: no layout is estimated faster than
#: the columns it computes.  Read over 57 steps of a 700 x 630 x 49 nest (NSSL, MYNN, RUC, RRTMGP), in ms a step:
#:
#: ======================================  ========  =====  =======
#: card and link (up, down)                 windows   read  formula
#: ======================================  ========  =====  =======
#: RTX 5070 Ti, 45 and 21 GB/s                whole    252      252
#: the same, 260 x 220                        whole     36       33
#: the same, 260 x 220                        9 x 2     87       89
#: the same                                   9 x 2    361      397
#: the same                                  15 x 2    408      407
#: RTX 4090, 24 and 17 GB/s                   6 x 1    585      598
#: the same                                   9 x 2    376      370
#: the same                                   9 x 2    393      370
#: the same                                  15 x 2    390      353
#: ======================================  ========  =====  =======
NEST_COLUMN_MS, NEST_WINDOW_MS, NEST_OPEN_WINDOWS = 5.7e-4, .5, 2.7


def _nest_solve_ms(shape, nz, rates):
    """Estimate the solving of one ordinary step of a nest in windows, one after the other, MYNN's walk left out."""
    _, _, ax, ay, wx, wy, _, _ = shape
    return ax * ay * (NEST_WINDOW_MS + wx * wy * (nz / 49) * NEST_COLUMN_MS * (610. / rates.device_copy))


def _device_shape(cfg, halo, device):
    """The windows of :func:`balanced_device_plan`'s answer as the time estimates read them."""
    tx, ty, count, red = device[:4]
    ax, ay = -(-cfg.nx // tx), -(-cfg.ny // ty)
    return tx, ty, ax, ay, _spec.balanced_window(cfg.nx, ax, halo), _spec.balanced_window(cfg.ny, ay, halo), halo, red


#: How far a large-eddy nest runs over the estimates of the severe nests above, out of main memory and on the card. One
#: nest was read, 340 x 340 x 64 with 6 GiB free on an RTX 5080, twice each way, the median of 60 steps: 10 windows of
#: 170 x 68 in two buffers took 242 and 236 ms for 155 estimated, 6 windows of 114 x 170 with the fields on the card 160
#: and 158 for 138. They only weigh one home of the fields against the other.
LES_HOST_OVER, LES_CARD_OVER = 1.55, 1.15


def _nest_device_ms(shape, cfg, store_bytes, rates):
    """One ordinary step of a large-eddy nest in windows whose fields stay on the card."""
    return LES_CARD_OVER * (_nest_solve_ms(shape, cfg.nz, rates)
                            + _device_copies_ms(shape, cfg, store_bytes, rates.device_copy))


def _nest_host_ms(shape, nz, nbuffers, up, down, rates, on_card=0, lost=0.):
    """Estimate one ordinary step of a nest in windows from the bytes it sends and the rates of this computer's link.

    ``up`` and ``down`` are the bytes a step sends each way, ``on_card`` those it copies between the windows and a home
    on the card, ``lost`` what MYNN's walk leaves empty in a window (:func:`mynn_walks`).
    """
    _, _, ax, ay, _, _, _, _ = shape
    count = ax * ay
    solve = _nest_solve_ms(shape, nz, rates) + on_card / 1e6 / rates.device_copy
    empty = count * lost * MYNN_PIECE_MS[min(nbuffers, 2)]
    # A buffer gives its results back before it takes the next window, so its two copies follow each other.
    copies = (up / 1e6 / (rates.h2d if ax == 1 else rates.h2d_pitch)
              + down / 1e6 / (rates.d2h if ax == 1 else rates.d2h_pitch))
    if nbuffers == 1:
        return solve + empty + copies
    solve = SIDE_BY_SIDE * solve + empty
    return max(solve, copies) + min(1., NEST_OPEN_WINDOWS / count) * min(solve, copies)


def offline_child_windows(cfg, options, machine, fp, halo, *, compact):
    """Select a fitting clamped window plan for an offline child.

    Balanced physical edges minimize the largest window for a given
    pair of counts. Keep the full halo and relaxation ownership. Test
    the actual rectangle at each candidate, never a one-row proxy.
    """
    from math import ceil
    from gpuwm.core import arwen_plus, streaming
    from tilestream.rings import build_ring_plan

    limit = options.max_redundancy
    host = host_snapshot_reserve(fp)
    if align_host_rows(cfg, options):
        host = with_aligned_rows(host, cfg, options)
    shapes = tuple(_window_shapes(cfg, halo, MAX_REDUNDANCY if limit is None else limit,
                                  host.align_writeback))
    host_budget = budget_for(machine, host)
    host = with_build_budget(host, host_budget)
    # The build ends before the first window is made, so what the running windows leave free is counted without it.
    running = with_build_budget(host, 0)
    cells = cfg.nx * cfg.ny * cfg.nz
    store = ceil(host.store_bytes(cells))
    spill = host.released_child.build_host_bytes()
    can_host = (store + spill <= machine.host_budget_bytes
                and host.released_child.build_card_floor_bytes() <= host_budget)
    automatic = options.mode == "auto" or arwen_plus._automatic_child(cfg)
    duplex = streaming.host_duplex_enabled(
        cfg, streaming.StreamingDecision(True, "host ring", nbuffers=2, ntiles=2))
    on_card_too = (compact and options.mode == "auto" and options.nbuffers is None
                   and (not cfg.bl_pbl_physics or int(cfg.nz) > 128))

    def price_of(shape, nb, way, width=None, footprint=running):
        _, _, ax, ay, wx, wy, _, _ = shape
        actual = with_child_window_count(footprint, ax * ay, way=way, edges=(2 * ay, 2 * ax))
        return ceil(with_mynn_width(actual, width).vram_bytes(wx * wy * cfg.nz, nb, (wx, wy)))

    def host_ring(shape, nb):
        tx, ty, _, _, _, _, h, _ = shape
        specs = _host_tile_specs(cfg, tx, ty, h, host.align_writeback)
        arena = build_ring_plan(specs, prefetch_depth=nb - 1)
        # With two buffers the bands a window finds changed come from the card and not from the store: 0.06 of the domain
        # with 6 or 9 windows, 0.11 with 15 (3.16, 3.30 and 3.48 GB read where whole windows would send 3.33, 3.51, 3.87).
        kept = arena.cells_by_kind()["mass"] / sum(s.cnx * s.cny for s in specs) if nb > 1 and duplex else 0.
        return specs, ceil(store * max(arena.plane_cells.values()) / (cfg.nx * cfg.ny)), kept

    def shortfall():
        """What two buffers lack, in the smallest layout; nothing where one fits and only takes longer."""
        if store + spill > machine.host_budget_bytes:
            return dict(host_shortfall_bytes=store + spill - machine.host_budget_bytes,
                        host_limit_bytes=machine.host_budget_bytes)
        cards, hosts = [], []
        for shape in shapes:
            price = price_of(shape, 2, edge_store.SENT)
            claim = store + max(host_ring(shape, 2)[1], spill) if price <= host_budget else 0
            if price > host_budget:
                cards.append(price)
            elif claim > machine.host_budget_bytes:
                hosts.append(claim)
            else:
                return {}
        if hosts:
            return dict(host_shortfall_bytes=min(hosts) - machine.host_budget_bytes,
                        host_limit_bytes=machine.host_budget_bytes)
        return dict(buffer_shortfall_bytes=min(cards) - host_budget) if cards else {}

    buffers = (2, 1) if options.nbuffers is None else (options.nbuffers,)
    rates = _transfer_rates(machine, cfg.nx, halo, host.align_writeback)
    # A nest with dry theta, or nudged to observations, whose tiles are forced takes the fewest windows, two buffers first.
    # Every other nest has each fitting layout scored with what the room beside it holds. Solving alone bounds a score from
    # below, so the search ends early.
    if not can_host:
        candidates = []
    elif automatic:
        candidates = sorted((_nest_solve_ms(shape, cfg.nz, rates) * (SIDE_BY_SIDE if nb == 2 else 1), nb, shape)
                            for shape in shapes for nb in buffers)
    else:
        candidates = [(0., nb, shape) for shape in sorted(shapes, key=_count_and_halo) for nb in buffers]
    carriers = busy_fields(cfg) if candidates else None
    found, too_large = [], []
    for least, nb, shape in candidates:
        tx, ty, ax, ay, wx, wy, h, red = shape
        if found and (not automatic or least > TIED * min(row[0] for row in found)):
            break
        if any(nb >= n and wx >= x and wy >= y for n, x, y in too_large):
            continue
        specs, ring, reused = host_ring(shape, nb)
        if store + max(ring, spill) > machine.host_budget_bytes:
            continue
        filled = fill_room(
            cfg, specs, nb, lambda way, width: price_of(shape, nb, way, width), host_budget,
            lambda up, down, on_card, lost: _nest_host_ms(shape, cfg.nz, nb, up * (1 - reused), down, rates, on_card, lost),
            edge_store.choices(cfg, shape, nb, rates), carriers=carriers, walks=mynn_walks(cfg, wx * wy, _processors(host), nb))
        if filled is None:
            too_large.append((nb, wx, wy))
            continue
        found.append((filled[0], nb, shape, ring, filled))
    if found:
        # Treat close forecasts as tied. Prefer the smaller workspace
        # class first, then fewer windows and a smaller per-buffer area.
        near = TIED * min(row[0] for row in found)
        ms, nb, shape, ring, (_, held, edges, kept, width) = min(
            (row for row in found if row[0] <= near),
            key=lambda row: (row[2][4] * row[2][5] > streaming.SHARED_TILE_WORKSPACE_MIN_COLS,
                             row[2][2] * row[2][3], row[2][4] * row[2][5], row[0]))
        tx, ty, ax, ay, wx, wy, h, red = shape
        detail = dict(balanced_window=(wx, wy), host_ring_bytes=ring,
                      align_writeback=host.align_writeback,
                      edge_data=edges.way, forcing_bank_bytes=edges.card_bytes,
                      host_claim_bytes=store + max(ring, spill),
                      **({"mynn_columns": width} if width else {}),
                      **card_home.detail_of(kept))
        if automatic:
            detail.update(predicted_ms=ms, transfer_rates=dict(vars(rates)))
            if nb == 1:
                detail.update(shortfall())
        if on_card_too:
            # A large-eddy nest's windows may also keep their fields on the card, one at a time. Whichever is estimated
            # to be faster runs: 340 x 340 x 64 on 6 GiB went from 6 windows on the card to 10 out of main memory.
            detail["predicted_ms"] = ms = LES_HOST_OVER * ms
            device = balanced_device_plan(cfg, options, machine, fp, halo)
            if device:
                device[-1]["predicted_ms"] = _nest_device_ms(_device_shape(cfg, halo, device), cfg, store, rates)
                if device[-1]["predicted_ms"] <= ms:
                    return device, None
        return None, dict(tile_nx=tx, tile_ny=ty, halo=h, ntiles=ax * ay, nbuffers=nb, redundancy=red,
                          resident_bytes=max(held, price_of(shape, nb, edges.way, width, host)),
                          budget_bytes=host_budget, detail=detail)
    if on_card_too or compact and options.nbuffers is None and (automatic or store + spill > machine.host_budget_bytes):
        # The device can still hold a window when the host store or its
        # ring will not fit. It has no host prefetch or second buffer.
        device = balanced_device_plan(cfg, options, machine, fp, halo)
        if device:
            device[-1].update(shortfall())
        return device, None
    return None, None


def host_snapshot_reserve(fp):
    """Calibrate the offline host build before splitting its spill budget."""
    from dataclasses import replace
    from tilestream import device_window

    model = fp.prepared_memory
    if not (model and model.snapshot_released and (getattr(model, "nest_route", False) or
            _nssl_window_profile(model.cfg) and device_window.eligible(model.cfg, model.options))):
        return fp
    # Real 300 m child launch high water, 11,706,575,872 B against a
    # 11,169,365,025 B snapshot. Retain the extra 5% for the build only.
    size = model.options.resident_snapshot_bytes
    opts = replace(model.options, resident_snapshot_bytes=size + (size + 19) // 20)
    return replace(fp, host_window_high_water=True,
                   prepared_memory=replace(model, options=opts, _cache={}))


def tile_candidates(n: int, *, max_tiles: int = 4096) -> list[int]:
    """Interior tile extents worth considering along an axis of length ``n``.

    ``ceil(n/k)`` for every tile count ``k``, which is what ``plan_tiles``
    would produce for ``k`` tiles and which contains every divisor of ``n`` as
    the subset where the division is exact.  Deduplicated and sorted
    descending, because the search wants the largest first.
    """
    return list(_tile_extents(int(n), int(max_tiles)))


@lru_cache(maxsize=256)
def _tile_extents(n: int, max_tiles: int) -> tuple[int, ...]:
    """:func:`tile_candidates`, worked out once: one plan of a nested run asks thousands of times for the same axis."""
    return tuple(sorted({n, *(-(-n // k) for k in range(1, min(n, max_tiles) + 1))}, reverse=True))


def ring_arena_fraction(nx: int, ny: int, tile_nx: int, tile_ny: int,
                        halo: int) -> float:
    """Ring arena as a fraction of the store, for ``write_mode="ring"``.

    Two facts decide it and the obvious formula gets both wrong:

    * **only bands a LATER tile reads are saved.**  A band its predecessors
      read is protected by ordering the read ahead of the write, which halves
      the saved set against a four-sided ``interior - erosion(halo)``
      estimate.  So the kept core is eroded on ONE side per axis, not two.
    * **a ragged trailing tile is read right through.**  Its compute window is
      the same width as every other tile's, so it reaches ``tile + halo - r``
      cells past its own interior (``r`` = the ragged remainder) and its
      neighbour has to save a band that deep instead of ``halo`` deep.

    Per axis, then, the saved depth is ``halo`` for every tile plus that
    overhang once, and the two axes compose as ``1 - (1-fx)(1-fy)``.
    VALIDATED against every arena ``rings.py`` has measured in bytes -- this
    is cells, and the two agree because the staggered ``+1``s are a small
    correction:

    ==================  ========  =========
    plan                measured  this
    ==================  ========  =========
    1950^2, tile 650      4.97%     4.85%
    3276^2, tile 546      5.84%     5.77%
    4608^2, tile 768      4.17%     4.12%
    5120^2, tile 512      6.19%     6.15%
    5395^2, tile 1079     2.98%     2.94%
    5412^2, tile 1353     2.39%     2.35%
    192^2,  tile 64      44.29%    43.75%
    3276^2, tile 512     24.46%    23.92%   <- 13 ragged tiles
    5182^2, tile 512     22.73%    22.70%   <- 21 ragged tiles
    ==================  ========  =========

    Every row is within 0.6 percentage points and always low, which is why the
    caller inflates it; the two ragged rows are the ones that prove the
    overhang term is doing something, since a model without it returns the
    exact-tiling answer for both.
    """
    def axis(n: int, t: int) -> float:
        n, t = int(n), int(t)
        ntiles = -(-n // t)
        remainder = n - (ntiles - 1) * t
        first = halo if remainder == t else min(n, t + halo - remainder)
        return min(1.0, (first + (ntiles - 1) * halo) / n)

    fx, fy = axis(nx, tile_nx), axis(ny, tile_ny)
    return 1.0 - (1.0 - fx) * (1.0 - fy)


#: Work done divided by work needed, for a tiling: the tile geometry's own
#: arithmetic (:func:`tilestream.spec.redundancy`), the one function and not
#: a copy, so the planner and a pinned tiling that never imports the planner
#: state the same number (A177).
redundancy = _spec.redundancy


def suggest_friendly_domains(nx: int, want_tile: int, *, span: int = 64,
                             count: int = 4) -> list[tuple[int, int]]:
    """``(n, tile)`` near ``nx`` that divide exactly at about ``want_tile``.

    Offered when the requested extent has no usable divisor, because "your
    domain is prime" is only half an answer.
    """
    out: list[tuple[int, int]] = []
    for delta in range(0, span + 1):
        for n in ({nx + delta, nx - delta} if delta else {nx}):
            if n < 2 * want_tile:
                continue
            best = max((t for t in _divisors(n)
                        if t <= want_tile), default=0)
            if best and best >= 0.75 * want_tile:
                out.append((n, best))
                if len(out) >= count:
                    return out
    return out


def _divisors(n: int) -> list[int]:
    out = []
    i = 1
    while i * i <= n:
        if n % i == 0:
            out.append(i)
            if i != n // i:
                out.append(n // i)
        i += 1
    return sorted(out)


# --------------------------------------------------------------------------
# the plan
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Plan:
    """What to run, and why.

    ``run_kwargs`` hands the whole thing to ``driver.run_tiled`` so that a
    caller never retypes a tile size::

        plan = autoplan.plan(cfg, autoplan.Machine.detect())
        driver.run_tiled(store, cfg, nsteps=N, **plan.run_kwargs)
    """

    mode: str                      # "resident" | "tiled"
    nx: int
    ny: int
    nz: int
    rung: str
    halo: int
    periodic: bool
    tile_nx: int
    tile_ny: int
    nbuffers: int
    write_mode: str
    ntiles_x: int
    ntiles_y: int
    window_nx: int
    window_ny: int
    ragged: bool
    redundancy: float
    vram_bytes: float
    vram_budget_bytes: int
    store_bytes: float
    arena_bytes: float
    host_budget_bytes: int
    footprint: Footprint
    machine: Machine
    notes: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    #: Per-axis periodicity, which is what ``plan_tiles`` actually needs.
    #: ``periodic`` above is their conjunction and is kept because it is what
    #: the sizing question ("can a window wrap at all") asks.  Defaulted so a
    #: caller that builds a Plan by hand still gets the old meaning.
    periodic_x: bool = True
    periodic_y: bool = True
    #: The offline child's whole-domain build: its share in pinned host
    #: memory, given back before the arena is made.  Zero on every other road
    #: and for a build the card holds.
    build_host_bytes: float = 0.0

    @property
    def cells(self) -> int:
        return self.nx * self.ny * self.nz

    @property
    def window_cells(self) -> int:
        return self.window_nx * self.window_ny * self.nz

    @property
    def ntiles(self) -> int:
        return self.ntiles_x * self.ntiles_y

    @property
    def host_bytes(self) -> float:
        """The pinned peak: the store and the larger of what sits beside it,
        the build's share first and the ring arena after it."""
        return self.store_bytes + max(self.arena_bytes, self.build_host_bytes)

    @property
    def run_kwargs(self) -> dict[str, Any]:
        """Keywords for ``driver.run_tiled`` -- empty for a resident plan."""
        if self.mode == "resident":
            return {}
        return dict(tile_nx=self.tile_nx, tile_ny=self.tile_ny,
                    halo=self.halo, nbuffers=self.nbuffers,
                    write_mode=self.write_mode, periodic=self.periodic,
                    periodic_x=self.periodic_x, periodic_y=self.periodic_y)

    def explain(self) -> str:
        """The plan and the reasoning for it, as text."""
        g = lambda b: f"{b / GIB:.2f} GiB"                      # noqa: E731
        prepared = self.footprint.prepared_memory
        pricing = (f"   ({self.footprint.bytes_per_cell:.0f} B/cell of VRAM,"
                   f" {self.footprint.store_bytes_per_cell:.1f} B/cell of store)"
                   if prepared is None else
                   "   (itemized independent prepared buffers, full unfused radiation peak)")
        lines = [
            "ArWen out-of-core plan",
            f"  domain        {self.nx} x {self.ny} x {self.nz}"
            f"  = {self.cells / 1e6:.1f} Mcell"
            f"   ({'periodic' if self.periodic else 'NOT periodic'})",
            f"  rung          {self.rung}{pricing}",
            f"  machine       {self.machine.name}:"
            f" {g(self.machine.vram_bytes)} VRAM"
            f" (budget {g(self.vram_budget_bytes)}),"
            f" {g(self.machine.host_bytes)} host RAM"
            f" (pinnable {g(self.machine.pinned_budget_bytes)},"
            f" from {self.machine.host_source})",
            "",
            f"DECISION: {self.mode.upper()}",
        ]
        if self.mode == "resident":
            lines += [
                f"  the whole domain fits on the card: {g(self.vram_bytes)}"
                f" of {g(self.vram_budget_bytes)}",
                "  no tiling, no halo, no host store, no pinned memory",
            ]
        else:
            lines += [
                f"  tile          {self.tile_nx} x {self.tile_ny}"
                f"   ({self.ntiles_x} x {self.ntiles_y} = {self.ntiles} tiles,"
                f" {'RAGGED' if self.ragged else 'exact: no ragged tile'})",
                f"  halo          {self.halo}"
                f"   = harness.halo_radius(cfg): 10 + 3*ns//2 and what reads beyond"
                f"   (never measured, never tuned)",
                f"  window        {self.window_nx} x {self.window_ny} x"
                f" {self.nz} = {self.window_cells / 1e6:.1f} Mcell"
                f"   -> redundancy {self.redundancy:.3f}x",
                f"  buffers       {self.nbuffers}"
                f"   ({g(self.footprint.buffer_bytes(self.window_cells, (self.window_nx, self.window_ny)))}"
                + (f" each above a {g(self.footprint.process_fixed_bytes)}"
                   " per-process fixed cost)" if prepared is None else
                   " of named pool storage each; separate compute streams)"),
                f"  write mode    {self.write_mode}"
                f"   (arena {self.arena_bytes / max(self.store_bytes, 1):.1%}"
                f" of the store)",
                f"  VRAM          {g(self.vram_bytes)} of"
                f" {g(self.vram_budget_bytes)}",
                f"  host RAM      store {g(self.store_bytes)}"
                f" + arena {g(self.arena_bytes)}"
                f" = {g(self.store_bytes + self.arena_bytes)}"
                f" of {g(self.host_budget_bytes)}",
            ]
            if self.build_host_bytes:
                child = self.footprint.released_child
                lines.append(
                    f"  child build   {g(child.build_bytes())} whole:"
                    f" {g(child.build_card_bytes())} on the card and"
                    f" {g(self.build_host_bytes)} through pinned host memory,"
                    f" beside the store {g(self.store_bytes + self.build_host_bytes)}"
                    f" of {g(self.host_budget_bytes)};"
                    f" given back before the tiles")
            if prepared is not None:
                fixed = prepared.fixed_terms()
                lines.append(
                    f"  memory basis  {g(fixed['template_resident_bytes'])} retained loader template; "
                    f"{g(fixed['cuda_context_bytes'] + fixed['local_memory_bytes'])} CUDA/local memory; "
                    f"15% allocator headroom and 0.50 GiB residual; "
                    f"{fixed['loader_rows']}-row initialization peak guarded")
        for note in self.notes:
            lines.append(f"  - {note}")
        for warn in self.warnings:
            lines.append(f"  ! {warn}")
        return "\n".join(lines)


def _prepared_memory_basis(fp: Footprint) -> str:
    """Describe the actual itemized costs in a prepared-buffer refusal."""
    memory = fp.prepared_memory
    fixed = memory.fixed_terms()
    if getattr(memory, "snapshot_road", False):
        # The offline child of `gpuwm downscale`: its whole state and physics
        # driver are built on the card first (gpuwm.core.prepared_tile_memory).
        whole = fixed["resident_snapshot_bytes"] / GIB
        released = getattr(memory, "snapshot_released", False)
        spilled = memory.build_host_bytes() if released else 0
        where = (
            f"given back before the tile buffers are built (that build costs "
            f"{memory.build_bytes() / GIB:.2f} GiB with the fill slab, the CUDA "
            f"context and the residual allowance, and what the card cannot "
            f"hold of it goes through host memory)" if spilled else
            f"built on the card before its store is filled and given back "
            f"before the tile buffers are built (that build costs "
            f"{memory.build_bytes() / GIB:.2f} GiB with the fill slab, the CUDA "
            f"context and the residual allowance, whatever the tiles)"
            if released else
            "kept on the card beside the tile buffers")
        return (
            f"The itemized envelope of this child includes {whole:.2f} GiB for "
            f"its whole-domain state and physics driver, {where}; "
            f"{fixed['cuda_context_bytes'] / GIB:.2f} GiB for the CUDA context, "
            f"{(fixed['k_tables_bytes'] + fixed['physics_tables_bytes']) / GIB:.2f} "
            f"GiB of shared lookup tables, each buffer's state, step workspace "
            f"and column workspace, and {fixed['unmodelled_bytes'] / GIB:.2f} GiB "
            f"of residual allowance.")
    return (
        f"The itemized envelope includes {fixed['template_resident_bytes'] / GIB:.2f} "
        f"GiB for the retained loader template, "
        f"{(fixed['cuda_context_bytes'] + fixed['local_memory_bytes']) / GIB:.2f} "
        f"GiB for CUDA context and kernel local memory, "
        f"{fixed['k_tables_bytes'] / GIB:.2f} GiB of shared lookup tables, "
        f"each buffer's independent state, scratch and unfused radiation "
        f"storage, 15% allocator headroom and "
        f"{fixed['unmodelled_bytes'] / GIB:.2f} GiB of residual allowance. "
        f"The {fixed['loader_rows']}-row initialization peak is also guarded.")


def plan(cfg, machine: Machine, *, footprint: Footprint | None = None,
         rung: str | None = None, write_mode: str = "ring",
         prefer_resident: bool = True, max_nbuffers: int = 3,
         allow_ragged: bool = True, prefer_exact: bool = True,
         max_redundancy: float | None = MAX_REDUNDANCY,
         minimum_halo: int | None = None, align_writeback: bool = False,
         host_need=None) -> Plan:
    """Decide how to run ``cfg`` on ``machine``, or refuse and say why.

    ``write_mode="ring"`` keeps one store plus a few per cent; ``"shadow"``
    keeps two full stores and is only worth asking for when a concurrent
    reader needs the untouched time-t domain.

    ``footprint`` / ``rung`` override the cost model.  Pass ``footprint`` when
    the configuration is not one of the four measured rungs and you have run
    :func:`measure_footprint` on it; ``rung`` when you just want a different
    row of :data:`FOOTPRINTS`.

    ``minimum_halo`` reserves a larger dependency envelope when the caller
    knows the acoustic count can grow, as under adaptive stepping. It never
    reduces the current config's halo; the same value sizes every candidate,
    arena and reported byte count.

    ``max_nbuffers`` caps the pipeline depth.  Two are taken whenever they
    fit even at the cost of a smaller tile (worth 1.32x, measured); a third
    only when it is free at the tile already chosen.

    ``allow_ragged`` and ``prefer_exact`` control what happens when no tile
    divides the domain: by default a ragged tiling is allowed and an exact
    one is preferred inside :data:`ARENA_TIE_BAND`.  ``allow_ragged=False``
    turns "no exact tile fits" into a ``geometry`` refusal, which is the
    accurate answer for an extent like a prime -- a bigger card will not help.

    ``max_redundancy`` refuses a tiling that does more than that multiple of
    the necessary work -- the failure mode where a card is so small that the
    only window that fits is barely wider than two halos, and the run would
    technically proceed while spending most of the machine on halo cells.
    Pass ``None`` to allow it anyway.  :data:`MAX_REDUNDANCY` names what it
    prevents.  The refusal's ``detail`` carries the tiling it refused
    (``tile``, ``ntiles``, ``window``, ``halo``, ``redundancy``, ``limit``)
    so a caller can quote it without parsing the sentence.

    ``host_need(store, arena)`` is the main memory a run holds with them,
    where the caller knows what stands beside the two.

    The boundary condition is read off ``cfg`` and constrains the search: on
    a non-periodic domain ``plan_tiles`` clamps the window inside the domain
    instead of wrapping and REFUSES a window wider than the domain, so tile
    plus two halos has to fit in ``nx`` and ``ny``.

    Raises :class:`CannotPlan` with ``.resource`` set to the binding resource
    -- ``"vram"``, ``"host"`` or ``"geometry"``.
    """
    if write_mode not in ("ring", "shadow"):
        raise ValueError(f"write_mode must be 'ring' or 'shadow', "
                         f"got {write_mode!r}")

    nx, ny, nz = int(cfg.nx), int(cfg.ny), int(cfg.nz)
    cells = nx * ny * nz
    halo = _harness.halo_radius(cfg)
    if minimum_halo is not None:
        halo = max(halo, int(minimum_halo))
    band = edge_band(cfg, halo)
    # PER AXIS.  ``open_x`` alone leaves y wrapping, and a plan that clamps
    # a wrapping axis corrupts its two boundary tile rows -- see
    # :func:`is_periodic`.
    periodic_x, periodic_y = is_periodic_x(cfg), is_periodic_y(cfg)
    periodic = periodic_x and periodic_y
    fp = footprint or footprint_for(cfg, rung=rung)
    # NOT ``machine.vram_budget_bytes``: at the RRTMGP rungs the radiation
    # call's measured transient is a bigger reservation than the percentage
    # headroom, and it is the one that decides the tile on a 16 GiB card.
    vram_budget = budget_for(machine, fp)
    host_budget = machine.host_budget_bytes
    fp = with_build_budget(fp, vram_budget)
    # AN ALLOWANCE THE RESERVATIONS ALREADY EXCEED IS REFUSED HERE, before
    # the tile search ever sees the number.  The search itself is total: it
    # finds no window and its refusal prints the budget raw -- which on
    # 2026-08-24 was "no tile fits in -2.68 GiB of VRAM" on a card sitting
    # at 8.38 GiB free, because a front end had frozen a 62 MiB
    # vram_budget_bytes from a probe taken while the card was running
    # another forecast, and the full rung's 2.74 GiB radiation reservation
    # took it negative.  A negative byte count in a user-facing message is
    # itself the defect: the breakage is not "no tile fits", it is that the
    # allowance is spent before any tile is priced, and the refusal has to
    # itemize WHO spent it or the reader cannot tell a full card from a
    # stale number.
    if vram_budget <= 0:
        headroom = int(machine.vram_bytes * machine.vram_headroom)
        excess = max(0, fp.radiation_transient_bytes - headroom)
        (wnx, wny), _ = smallest_legal_window(cfg, halo, balanced=bool(fp.prepared_memory))
        floor = fp.vram_bytes(wnx * wny * nz, 1)
        if fp.prepared_memory is not None:
            raise CannotPlan(
                f"the VRAM allowance is spent before any tile is priced: "
                f"the planner was handed {machine.vram_bytes / GIB:.2f} GiB "
                f"and {machine.vram_headroom:.0%} first-use headroom withholds "
                f"{headroom / GIB:.2f} GiB. The smallest legal compute window "
                f"at halo {halo} is {wnx} x {wny} x {nz}; its complete "
                f"one-buffer envelope is {floor / GIB:.2f} GiB. "
                f"{_prepared_memory_basis(fp)} Free VRAM or raise the allowance "
                f"before choosing a tile.",
                "vram", dict(vram_allowance_bytes=int(machine.vram_bytes),
                             headroom_withheld_bytes=int(headroom),
                             radiation_transient_bytes=int(fp.radiation_transient_bytes),
                             radiation_transient_excess_bytes=int(excess),
                             floor_bytes=float(floor), vram_budget=int(vram_budget)))
        raise CannotPlan(
            f"the VRAM allowance is spent before any tile is priced: the "
            f"planner was handed {machine.vram_bytes / GIB:.2f} GiB, the "
            f"{machine.vram_headroom:.0%} first-use headroom withholds "
            f"{headroom / GIB:.2f} GiB of it and the {fp.rung} rung's "
            f"measured radiation transient reserves another "
            f"{excess / GIB:.2f} GiB (allocated and freed inside each "
            f"radiation call, so it is held back once per process rather "
            f"than priced into any tile), leaving the tile search "
            f"{max(0, -vram_budget) / GIB:.2f} GiB short of empty.  No tile "
            f"size can help: the smallest window at halo {halo} would still "
            f"add {floor / GIB:.2f} GiB on top "
            f"({fp.process_fixed_bytes / GIB:.2f} GiB of that the "
            f"per-process fixed cost of the {fp.rung} rung), so nothing "
            f"plans below roughly "
            f"{(fp.radiation_transient_bytes + floor) / GIB:.2f} GiB; free "
            f"VRAM, raise the allowance past that, or -- if the allowance "
            f"was captured from a probe while the card was busy -- "
            f"re-derive it from the card as it is now.",
            "vram", dict(vram_allowance_bytes=int(machine.vram_bytes),
                         headroom_withheld_bytes=int(headroom),
                         radiation_transient_bytes=int(
                             fp.radiation_transient_bytes),
                         radiation_transient_excess_bytes=int(excess),
                         floor_bytes=float(floor),
                         vram_budget=int(vram_budget)))
    notes: list[str] = []
    warnings: list[str] = []
    if fp.radiation_transient_bytes:
        notes.append(
            f"{fp.radiation_transient_bytes / GIB:.2f} GiB is reserved for "
            f"the {fp.rung} rung's RRTMGP per-call transient, which is "
            f"allocated and freed inside one radiation step and so is never "
            f"part of a domain's price; it REPLACES the "
            f"{VRAM_HEADROOM:.0%} headroom rather than adding to it")

    # ---------------------------------------------------------- resident?
    resident = fp.resident_bytes(cells)
    if prefer_resident and resident <= vram_budget:
        return Plan(mode="resident", nx=nx, ny=ny, nz=nz, rung=fp.rung,
                    halo=halo, periodic=periodic, periodic_x=periodic_x,
                    periodic_y=periodic_y, tile_nx=nx, tile_ny=ny,
                    nbuffers=1, write_mode="n/a", ntiles_x=1, ntiles_y=1,
                    window_nx=nx, window_ny=ny, ragged=False, redundancy=1.0,
                    vram_bytes=resident, vram_budget_bytes=vram_budget,
                    store_bytes=0.0, arena_bytes=0.0,
                    host_budget_bytes=host_budget, footprint=fp,
                    machine=machine,
                    notes=("a resident run is always faster than a tiled one:"
                           " no halo redundancy, no gather, no scatter",))
    notes.append(
        f"resident would need {resident / GIB:.2f} GiB of VRAM against a "
        f"{vram_budget / GIB:.2f} GiB budget, so the domain is tiled")

    # The resident question above pays no tiled scratch or host padding.
    if align_writeback:
        fp = with_aligned_rows(fp, cfg)
    # ------------------------------------------------------- host store?
    store = fp.store_bytes(cells)
    if write_mode == "shadow" and 2.0 * store > host_budget:
        raise CannotPlan(
            machine.host_refusal(2.0 * store) or
            f"shadow mode needs two full stores, {2 * store / GIB:.2f} GiB of "
            f"pinned host RAM, and only {host_budget / GIB:.2f} GiB may be "
            f"pinned ({machine.host_words})."
            f"  write_mode='ring' needs one store plus a few per cent.",
            "host", dict(store_bytes=store, host_need_bytes=int(2 * store),
                         host_budget=host_budget))
    # The store is filled while the child it is copied from is alive, so what
    # that child holds in host memory is pinned beside the whole store.  It is
    # given back before the ring arena is made, which is checked below.
    build_host = check_build_host(fp, store, host_budget, machine)
    if store > host_budget:
        biggest = _largest_square_store(fp, host_budget, nz)
        raise CannotPlan(
            machine.host_refusal(store) or
            f"the domain store alone is {store / GIB:.2f} GiB of pinned host "
            f"RAM and only {host_budget / GIB:.2f} GiB may be pinned "
            f"({machine.host_words}).  The largest square domain this "
            f"machine can hold at {fp.rung} is {biggest}^2 x {nz}.",
            "host", dict(store_bytes=store, host_budget=host_budget,
                         largest_square=biggest))

    # ------------------------------------------------------ the tile search
    @cache
    def widest(nbuffers):
        return _max_window_cells(fp, nbuffers, vram_budget)

    def search(arena_fits=None):
        best, ragged_only = None, False
        for nbuffers in range(1, max(1, int(max_nbuffers)) + 1):
            window_cells = widest(nbuffers)
            if window_cells <= 0:
                continue
            cand = _fitting_tile(fp, nx, ny, nz, halo, window_cells, nbuffers,
                                 vram_budget, periodic_x, periodic_y,
                                 allow_ragged, prefer_exact, band=band,
                                 arena_fits=arena_fits)
            if cand is None:
                continue
            if cand.get("ragged_only"):
                ragged_only = True
                continue
            score = cand["redundancy"] / (OVERLAP_GAIN if nbuffers >= 2 else 1.0)
            cand.update(nbuffers=nbuffers, score=score)
            if best is None or score < best["score"] - 1e-12:
                best = cand
        return best, ragged_only

    best, ragged_only = search()
    if best is not None and write_mode == "ring":
        # The best tile for the card may leave a ragged row that main memory
        # has no room for, where a slightly smaller tile leaves none: 1760 x
        # 1408 x 49 beside 64 GB ran on an 8 GB card and was refused on 10 GB.
        # Where nothing leaves room for all that stands beside the arena, a tiling
        # is still named, and the whole need refuses it.
        def pins(store, arena):
            return store + arena

        for need in (host_need or pins, pins):
            def arena_fits(fraction, need=need):
                return need(store, store * fraction * 1.05) <= host_budget

            if arena_fits(best["arena_fraction"]):
                break
            other = search(arena_fits)[0]
            if other is not None and (max_redundancy is None or other["redundancy"] <= max_redundancy):
                best = other
                break

    if best is None and ragged_only:
        want = _max_window_cells(fp, 1, vram_budget) // nz
        suggestions = suggest_friendly_domains(nx, int(want ** 0.5) or 1)
        raise CannotPlan(
            f"allow_ragged=False and no tile that DIVIDES {nx}x{ny} has a "
            f"compute window small enough to fit "
            f"{vram_budget / GIB:.2f} GiB of VRAM"
            + (f"; {', '.join(f'nx={n} divides by {t}' for n, t in suggestions)}"
               if suggestions else "")
            + ".  Tiles that do not divide the domain would fit; pass "
              "allow_ragged=True to accept the ring arena they cost.",
            "geometry", dict(nx=nx, ny=ny))

    if best is None:
        # WHICH resource emptied the search is derived, not asserted: the
        # same search with an unbounded window says whether ANY tile is
        # geometrically legal.  A scaling sweep hit exactly this seam -- its
        # 32^2 forced-tiled arm was refused "no tile fits in 13.26 GiB of
        # VRAM" while every larger arm planned, because on a non-periodic
        # axis spec.plan_tiles refuses tile + 2*halo > n, so at nx <= 2*halo
        # the candidate set is empty AT ANY BUDGET and the card was never
        # the constraint.  Blaming VRAM there sends the user shopping for a
        # bigger card that would change nothing.
        if _geometry_admits_no_tile(nx, ny, nz, halo, periodic_x, periodic_y,
                                    allow_ragged, band=band):
            raise CannotPlan(
                _too_small_to_tile_message(nx, ny, halo, periodic_x,
                                           periodic_y, fp, cells,
                                           vram_budget, band=band),
                "geometry", dict(nx=nx, ny=ny, halo=halo,
                                 periodic_x=periodic_x,
                                 periodic_y=periodic_y, band=band))
        # The smallest window the geometry admits.  A forced domain's
        # relaxation zone rules out every tiling that puts a seam between
        # halo and zone + halo cells from an edge (spec.edge_band_unowned),
        # so with a zone sized in parent cells that window is far wider
        # than a one-cell tile's, and pricing the one-cell window would
        # tell the user the card holds a tile it cannot run.
        # What the build can leave to main memory is no floor on the card: held to the budget, it was named as the limit
        # with the budget's own figure.
        least = with_build_budget(fp, 0)
        limit = MAX_REDUNDANCY if max_redundancy is None else max_redundancy
        for balanced in ((True, False) if fp.prepared_memory else (False,)):
            (wnx, wny), counts = smallest_legal_window(cfg, halo, balanced=balanced, aligned=align_writeback, limit=limit)
            held = least if counts is None else with_child_window_count(
                least, counts[0] * counts[1], way=edge_store.SENT, edges=(2 * counts[1], 2 * counts[0]))
            floor = held.vram_bytes(wnx * wny * nz, 1, (wnx, wny))
            if floor > vram_budget:
                break               # else another limit stopped that search, and this one asked for equal tiles
        cost_basis = (
            f". {_prepared_memory_basis(fp)}" if fp.prepared_memory is not None
            else f" ({fp.process_fixed_bytes / GIB:.2f} GiB of that is the "
            f"per-process fixed cost of the {fp.rung} rung, which no tile "
            f"size can reduce).")
        window = (f"{wnx}^2 x {nz}" if wnx == wny else
                  f"{wnx} x {wny} x {nz}")
        zone = (f" (every seam at least zone + halo = {band + halo} cells "
                f"from a forced edge or no more than the halo's {halo} "
                f"cells from it, for the {band}-cell zone at its edges)"
                if band > 0 else "")
        build = None if least.released_child is None else least.released_child.build_card_bytes()
        costs = (f"one buffer of it already costs {floor / GIB:.2f} GiB"
                 if build is None or build < floor else
                 f"no smaller window would help: building the child, before any tile and with all it can "
                 f"spare in host memory, already costs {build / GIB:.2f} GiB")
        raise CannotPlan(
            f"no tile fits in {vram_budget / GIB:.2f} GiB of VRAM: the "
            f"smallest legal compute window at halo {halo}{zone} is "
            f"{window} and {costs}"
            f"{cost_basis}",
            "vram", dict(vram_budget=vram_budget, floor_bytes=floor))

    # A second buffer that costs a smaller tile is still usually worth it, but
    # a THIRD is taken only when it is free at the tile already chosen -- the
    # measured 1.32x is what two buffers buy, and nothing was measured for a
    # third beyond "it does not hurt".
    tile_nx, tile_ny = best["tile_nx"], best["tile_ny"]
    window_shape = (best["window_nx"], best["window_ny"])
    window_cells = best["window_nx"] * best["window_ny"] * nz
    nbuffers = best["nbuffers"]
    ntiles = best["ntiles_x"] * best["ntiles_y"]
    # AT THE TILE'S OWN WINDOW from here on.  The search above admitted this
    # tile through a shape-free bound over every rectangle of its area; the
    # plan's price, and the buffer count it can afford, are those of the
    # rectangle it actually chose -- which never costs more than the bound
    # that admitted it, so nothing admitted here was refused there.
    while (nbuffers < max_nbuffers and nbuffers < ntiles
           and fp.vram_bytes(window_cells, nbuffers + 1, window_shape) <= vram_budget):
        nbuffers += 1
    if nbuffers > ntiles:
        nbuffers = max(1, ntiles)
        notes.append("buffer count clamped to the tile count: a buffer that "
                     "never serves a tile is dead VRAM")

    if nbuffers == 1:
        warnings.append(
            "only one tile buffer fits, so no gather overlaps any compute; "
            "the measured cost of that on dry dynamics is 1.32x")

    # ------------------------------------------------------------- arithmetic
    vram = fp.vram_bytes(window_cells, nbuffers, window_shape)
    if write_mode == "ring":
        frac = ring_arena_fraction(nx, ny, tile_nx, tile_ny, halo)
        arena = store * frac * 1.05          # the model runs 0.1-0.6 pp low
    else:
        arena = store
    if store + arena > host_budget:
        raise CannotPlan(
            machine.host_refusal(store + arena) or
            f"store {store / GIB:.2f} GiB + {write_mode} arena "
            f"{arena / GIB:.2f} GiB = {(store + arena) / GIB:.2f} GiB of "
            f"pinned host RAM against a {host_budget / GIB:.2f} GiB budget "
            f"({machine.host_words})."
            + ("  The arena is this large because the tile does not divide "
               "the domain and a ragged trailing tile is read right through."
               if best["ragged"] else ""),
            "host", dict(store_bytes=store, arena_bytes=arena,
                         host_budget=host_budget))

    if max_redundancy is not None and best["redundancy"] > max_redundancy:
        refused = dict(redundancy=best["redundancy"], tile=(tile_nx, tile_ny),
                       ntiles=int(ntiles),
                       window=(best["window_nx"], best["window_ny"]),
                       halo=int(halo), limit=float(max_redundancy),
                       nbuffers=int(nbuffers), vram_bytes=float(vram),
                       vram_budget=int(vram_budget))
        # The resource is derived the same way as the empty-search case
        # above: if an UNBOUNDED budget still cannot beat the limit, the
        # tile is capped by the domain's own geometry (a non-periodic axis
        # admits no tile wider than n - 2*halo; a small periodic domain is
        # halo-dominated whatever the tile) and no card fixes it.  Only when
        # a bigger budget WOULD admit a better tile is this a VRAM problem.
        roomy = _best_tile(nx, ny, nz, halo,
                           _unbounded_window_cells(nx, ny, nz, halo),
                           periodic_x, periodic_y, allow_ragged, prefer_exact,
                           band=band)
        geometry_capped = (roomy is None or roomy.get("ragged_only")
                           or roomy["redundancy"] > max_redundancy)
        if geometry_capped:
            resident_note = (
                f"  This domain's resident footprint is "
                f"{resident / GIB:.2f} GiB against the {vram_budget / GIB:.2f}"
                f" GiB budget, so run it RESIDENT ([tiles] off, or mode = "
                f"'auto') instead of streaming it."
                if resident <= vram_budget else
                f"  Resident needs {resident / GIB:.2f} GiB against "
                f"{vram_budget / GIB:.2f} GiB, so neither shape of this run "
                f"fits this card.")
            clamp = (" a non-periodic axis admits no tile wider than "
                     f"n - 2*halo (x cap {nx - 2 * halo}, y cap "
                     f"{ny - 2 * halo}),"
                     if not (periodic_x and periodic_y) else
                     " every compute window carries 2*halo cells per axis,")
            raise CannotPlan(
                f"the domain is too small to tile efficiently at halo "
                f"{halo}:{clamp} so the best legal tiling is "
                f"{tile_nx}x{tile_ny} inside a "
                f"{best['window_nx']}x{best['window_ny']} window and does "
                f"{best['redundancy']:.2f}x the necessary work (limit "
                f"{max_redundancy:.2f}x) AT ANY BUDGET -- a bigger card "
                f"changes nothing.{resident_note}  Pass max_redundancy=None "
                f"([tiles] max_redundancy = false in a forecast "
                f"configuration) to stream it anyway.",
                "geometry", refused)
        cost_basis = (
            f"the {vram_budget / GIB:.2f} GiB budget limits the complete "
            f"independent-buffer envelope. {_prepared_memory_basis(fp)} "
            if fp.prepared_memory is not None else
            f"{fp.process_fixed_bytes / GIB:.2f} GiB of the "
            f"{vram_budget / GIB:.2f} GiB budget is the {fp.rung} rung's "
            f"per-process fixed cost before any tile exists. ")
        raise CannotPlan(
            f"the largest tile that fits is {tile_nx}x{tile_ny} inside a "
            f"{best['window_nx']}x{best['window_ny']} window, so "
            f"{best['redundancy']:.2f}x of the necessary work would be done "
            f"on halo cells (limit {max_redundancy:.2f}x).  This is a VRAM "
            f"problem: {cost_basis} Pass "
            f"max_redundancy=None ([tiles] max_redundancy = false in a "
            f"forecast configuration) to run it anyway.",
            "vram", refused)

    # ----------------------------------------------------------------- notes
    fraction = arena / store if store else 0.0
    if best["ragged"]:
        trailing = (nx - (best["ntiles_x"] - 1) * tile_nx,
                    ny - (best["ntiles_y"] - 1) * tile_ny)
        line = (f"the tile does NOT divide the domain: the trailing tile is "
                f"{trailing[0]}x{trailing[1]} against {tile_nx}x{tile_ny}, "
                f"and a tile narrower than its neighbours' compute window is "
                f"read right through")
        if write_mode == "ring" and fraction > EXPENSIVE_ARENA:
            suggestions = suggest_friendly_domains(nx, max(tile_nx, tile_ny))
            warnings.append(
                line + f" -- {fraction:.1%} of the store in ring arena, "
                f"against the 2-6% an exact tiling costs"
                + (f"; {', '.join(f'nx={n} divides by {t}' for n, t in suggestions)}"
                   if suggestions else ""))
        else:
            notes.append(
                line + f", but only just: the ring arena is {fraction:.1%} of "
                f"the store, inside the 2-6% an exact tiling costs")
    else:
        notes.append("the tile divides the domain exactly, so there is no "
                     "ragged trailing tile to be read right through")

    if nbuffers > 1 and ntiles < MIN_TILES_PER_BUFFER * nbuffers:
        warnings.append(
            f"{ntiles} tiles against {nbuffers} buffers leaves the pipeline "
            f"little to overlap; in the measured tax curve this is the shape "
            f"where the largest tile lost 10.6% to a smaller one despite "
            f"doing less work.  A tile one step down the ladder may be "
            f"faster here -- pass a smaller max_nbuffers, or accept it")

    if min(best["window_nx"], best["window_ny"]) < MIN_COMPUTE_WINDOW:
        warnings.append(
            f"compute window {best['window_nx']}x{best['window_ny']} is below "
            f"the {MIN_COMPUTE_WINDOW}-cell edge this project benchmarks "
            f"above; the window's arithmetic rate is flat from ~256 up "
            f"(measured), so what this costs is the tiling tax in the "
            f"{best['redundancy']:.3f}x redundancy above, not occupancy")

    notes.append(
        f"halo {halo} from harness.halo_radius(cfg) at time_step_sound="
        f"{int(cfg.time_step_sound)}; a halo below it is bit-wrong AND "
        f"faster, so it is never inferred from a measurement")
    if not periodic:
        clamped = ", ".join(a for a, p in (("x", periodic_x), ("y", periodic_y))
                            if not p)
        notes.append(
            f"the {clamped} axis is specified/open/nested, so its tile "
            f"windows are clamped inside the domain rather than wrapped and "
            f"{best['window_nx']}x{best['window_ny']} had to fit inside "
            f"{nx}x{ny} -- which is what bounds the tile here")

    return Plan(mode="tiled", nx=nx, ny=ny, nz=nz, rung=fp.rung, halo=halo,
                periodic=periodic, periodic_x=periodic_x,
                periodic_y=periodic_y, tile_nx=tile_nx, tile_ny=tile_ny,
                nbuffers=nbuffers, write_mode=write_mode,
                ntiles_x=best["ntiles_x"], ntiles_y=best["ntiles_y"],
                window_nx=best["window_nx"], window_ny=best["window_ny"],
                ragged=best["ragged"], redundancy=best["redundancy"],
                vram_bytes=vram, vram_budget_bytes=vram_budget,
                store_bytes=store, arena_bytes=arena,
                host_budget_bytes=host_budget, footprint=fp, machine=machine,
                notes=tuple(notes), warnings=tuple(warnings),
                build_host_bytes=build_host)


def check_build_host(fp: Footprint, store: float, host_budget: int,
                     machine: Machine) -> int:
    """A child build's share in pinned host memory, or a ``host`` refusal.

    Priced beside the whole store, which is filled while the child is alive.
    Zero for every footprint whose build the card holds.
    """
    memory = fp.released_child
    if memory is None:
        return 0
    spilled = int(memory.build_host_bytes())
    # Kernels dereference the mapped build directly. The transfer store
    # can overflow to ordinary RAM, but every live build block must lock.
    if spilled and machine.phase_room is not None and spilled > machine.pinned_budget_bytes:
        raise CannotPlan(
            f"Building this child needs {spilled / GIB:.2f} GiB of mapped "
            f"host RAM, above the {machine.pinned_budget_bytes / GIB:.2f} "
            "GiB page-locking budget.",
            "host", dict(store_bytes=store, build_host_bytes=spilled,
                         host_need_bytes=int(store + spilled), host_budget=host_budget,
                         pinned_budget_bytes=machine.pinned_budget_bytes))
    if spilled and store + spilled > host_budget:
        need = store + spilled
        raise CannotPlan(
            machine.host_refusal(need) or
            f"building this child needs {need / GIB:.2f} GiB of pinned host "
            f"RAM at once, {store / GIB:.2f} GiB for its store and "
            f"{spilled / GIB:.2f} GiB for the part of its "
            f"{memory.build_bytes() / GIB:.2f} GiB build that the card's "
            f"{memory.build_card_bytes() / GIB:.2f} GiB cannot hold, and only "
            f"{host_budget / GIB:.2f} GiB may be pinned "
            f"({machine.host_words}).",
            "host", dict(store_bytes=store, build_host_bytes=spilled,
                         host_need_bytes=int(need), host_budget=host_budget,
                         pinned_fraction=float(machine.pinned_fraction)))
    return spilled


def _max_window_cells(fp: Footprint, nbuffers: int, budget: int) -> int:
    """Largest compute window, in cells, that ``nbuffers`` buffers can hold."""
    if fp.prepared_memory is not None:
        bound = fp.prepared_memory.max_window_cells(nbuffers, budget)
        if not fp.host_window_high_water:
            return bound
        nz = fp.prepared_memory.nz
        lo, hi = 0, bound // nz
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if fp.vram_bytes(mid * nz, nbuffers) <= budget:
                lo = mid
            else:
                hi = mid - 1
        return lo * nz
    if fp.released_build is not None and fp.released_build.build_card_bytes() > budget:
        return 0
    room = (budget / VRAM_SAFETY - CUDA_CONTEXT_BYTES
            - fp.process_fixed_bytes - fp.domain_fixed_bytes)
    room = room / nbuffers - fp.buffer_fixed_bytes
    cells = int(room / fp.bytes_per_cell) if room > 0 else 0
    if fp.band[0]:
        # The frame along the window's sides comes off the room.  Each round starts from the other side of the answer,
        # so an odd number of them ends below it.
        for _ in range(3):
            cells = int(max(0., room - fp.band_bytes(cells)) / fp.bytes_per_cell)
    if fp.closure is not None and cells and fp.vram_bytes(cells, nbuffers) > budget:
        # The smaller the window, the more of the solve stands beside it.
        nz = fp.closure[0]
        low, high = 0, cells // nz
        while low < high:
            middle = (low + high + 1) // 2
            low, high = (middle, high) if fp.vram_bytes(middle * nz, nbuffers) <= budget else (low, middle - 1)
        cells = low * nz
    if fp.released_build is None or fp.classic_lw_context is None or not cells:
        return cells
    # The classic longwave call is priced by the window too and is not in the
    # inversion above.  A released child has nothing else beside its tiles, so
    # they grow until it counts: a 686x618 RRTM child was planned at 14.9 GiB
    # in a budget of 13.6.  The price is well over what such tiles take, so no
    # child gets a smaller window than when it was charged whole beside them.
    nz = fp.classic_lw_context[0]
    kept = room - fp.released_build.fixed_terms()["resident_snapshot_bytes"] / nbuffers
    low = max(0, int((kept - fp.band_bytes(cells)) / fp.bytes_per_cell) // nz)
    high = max(low, cells // nz)
    while low < high:
        middle = (low + high + 1) // 2
        if fp.vram_bytes(middle * nz, nbuffers) <= budget:
            low = middle
        else:
            high = middle - 1
    return low * nz


def _unbounded_window_cells(nx: int, ny: int, nz: int, halo: int) -> int:
    """A window budget no legal candidate can exceed, for feasibility probes.

    The widest window any candidate produces is the whole domain plus a full
    halo on every side, so handing :func:`_best_tile` this many cells asks a
    pure GEOMETRY question: does any tile exist at any budget?
    """
    return (nx + 2 * halo) * (ny + 2 * halo) * nz


def _geometry_admits_no_tile(nx: int, ny: int, nz: int, halo: int,
                             periodic_x: bool, periodic_y: bool,
                             allow_ragged: bool, band: int = 0) -> bool:
    """Whether the tile search is empty AT ANY BUDGET.

    True exactly when the domain's own geometry -- in practice a
    non-periodic axis, where ``spec.plan_tiles`` refuses any window wider
    than the axis, so no tile exists once ``n <= 2*halo`` -- is what empties
    the search.  On a fully periodic domain this is never true: ``tile = n``
    is always a legal candidate there.
    """
    probe = _best_tile(nx, ny, nz, halo,
                       _unbounded_window_cells(nx, ny, nz, halo),
                       periodic_x, periodic_y, allow_ragged, band=band)
    return probe is None or bool(probe.get("ragged_only"))


def _smallest_legal_tile(n: int, halo: int, periodic: bool,
                         band: int, step: int = 1) -> int:
    """The narrowest interior extent the tile search admits along one axis.

    1 without a relaxation band, which keeps the one-cell window the VRAM
    refusal has always priced.  With one, the narrowest candidate whose
    window fits the axis and whose tiles' interiors, widened by the halo,
    reach no zone of an edge their windows do not reach
    (:func:`tilestream.spec.edge_band_unowned`); ``n`` when no candidate
    does, a case the geometry refusal reports first.  ``step``: the cells a
    tile's width is rounded up to, as the search rounds it.
    """
    if periodic or band <= 0:
        return 1
    for tile in sorted({-(-tile // step) * step for tile in tile_candidates(n)}):
        if tile + 2 * halo <= n and not _spec.edge_band_unowned(
                n, tile, halo, band):
            return tile
    return int(n)


def _too_small_to_tile_message(nx: int, ny: int, halo: int, periodic_x: bool,
                               periodic_y: bool, fp: Footprint, cells: int,
                               vram_budget: int, *, band: int = 0) -> str:
    """The geometry refusal, with the remedy that actually helps.

    A domain in this state is SMALL -- the clamp only empties the search at
    ``n <= 2*halo`` per non-periodic axis -- so the remedy is almost always
    to run it resident, and the message computes that instead of gesturing
    at it.
    """
    caps = []
    if not periodic_x:
        caps.append(f"x admits no tile wider than nx - 2*halo = "
                    f"{nx - 2 * halo}")
    if not periodic_y:
        caps.append(f"y admits no tile wider than ny - 2*halo = "
                    f"{ny - 2 * halo}")
    resident = fp.resident_bytes(cells)
    remedy = (f"this domain's resident footprint is {resident / GIB:.2f} GiB "
              f"against the {vram_budget / GIB:.2f} GiB budget, so run it "
              f"RESIDENT ([tiles] off, or mode = 'auto')"
              if resident <= vram_budget else
              f"resident needs {resident / GIB:.2f} GiB against "
              f"{vram_budget / GIB:.2f} GiB, so neither shape of this run "
              f"fits this card")
    zone = ""
    if band > 0:
        # spec.edge_band_unowned: a zone cell of an edge the tile does not
        # own, within the halo of its interior, runs unrelaxed and the
        # tiled run stops matching the resident one.
        zone = (f"  The domain is boundary-forced with a {band}-cell "
                f"zone at its edges, and every seam has to sit at least "
                f"zone + halo = {band + halo} cells from a forced edge or "
                f"no more than the halo's {halo} cells from it, or the "
                f"tile beside it would run zone cells with no "
                f"relaxation.")
    return (f"the domain cannot be tiled at all at halo {halo}: on a "
            f"non-periodic axis the transport refuses any compute window "
            f"wider than the domain (tile + 2*halo <= n), and at "
            f"{nx}x{ny} that leaves no legal tile -- {'; '.join(caps)}."
            f"{zone}  "
            f"No card size changes this; {remedy}.  A larger domain tiles "
            f"fine, which is why a size sweep sees its SMALLEST arm refused.")


#: How many times :func:`_fitting_tile` narrows the window before giving up
#: on a buffer count; each pass drops at least one column, and in practice
#: one pass clears a step in the price.
_FIT_PASSES = 64


def _fitting_tile(fp: Footprint, nx: int, ny: int, nz: int, halo: int,
                  window_cells: int, nbuffers: int, vram_budget: int,
                  periodic_x: bool, periodic_y: bool, allow_ragged: bool,
                  prefer_exact: bool = True, *, band: int = 0,
                  arena_fits=None) -> dict | None:
    """:func:`_best_tile`, held to the budget at the window it chose.

    ``window_cells`` comes from a shape-free bound priced at an area at least
    the window's, which admits only what fits while no smaller window costs
    more.  A term that steps DOWN as the window grows breaks that: Morrison
    takes one call (the whole WORK stack, up to 128 MiB) below its floor and
    one-volume chunks above it, so a 224 x 145 window cost 119 MB more than
    the 32,945-column bound that admitted it and the plan exceeded its own
    budget (2.9.7 R5, tests/test_prepared_tile_memory.py, 563 x 326 Morrison
    at 6.41 GiB).  The chosen window is priced exactly; when it does not fit,
    the search runs again strictly below it.  Only the itemized prepared
    model carries such a term; the rung footprint's bound is its price.
    """
    for _ in range(_FIT_PASSES):
        cand = _best_tile(nx, ny, nz, halo, window_cells, periodic_x,
                          periodic_y, allow_ragged, prefer_exact, band=band,
                          align_writeback=fp.align_writeback, arena_fits=arena_fits)
        if cand is None or cand.get("ragged_only") or fp.prepared_memory is None:
            return cand
        cells = cand["window_nx"] * cand["window_ny"] * nz
        if fp.vram_bytes(cells, nbuffers,
                         (cand["window_nx"], cand["window_ny"])) <= vram_budget:
            return cand
        window_cells = cells - nz
        if window_cells <= 0:
            return None
    return None


def _best_tile(nx: int, ny: int, nz: int, halo: int, window_cells: int,
               periodic_x: bool, periodic_y: bool, allow_ragged: bool,
               prefer_exact: bool = True, *, band: int = 0,
               align_writeback: bool = False, arena_fits=None) -> dict | None:
    """The best tile whose compute window fits ``window_cells``.

    Lowest redundancy wins; everything within :data:`ARENA_TIE_BAND` of it is
    decided on ring arena instead, and a tie there goes to the tiling with
    fewer tiles.  The two axes are searched independently, which matters: on a
    12 GiB card a 4096^2 dry domain comes out as 1024 x 512 tiles at 1.096x
    redundancy, against 1.129x for the largest SQUARE tile whose window fits
    the same VRAM.  A square-tile search would have left that on the table.

    ``ragged_only`` in the result says the search found candidates and
    rejected all of them for raggedness, which is a geometry refusal and not
    a VRAM one -- the caller needs to tell the user which.

    ``arena_fits(fraction)`` leaves out a tiling whose ring arena, that
    fraction of the store, main memory has no room for.
    """
    cap = window_cells // nz
    if cap <= 0:
        return None
    saw_ragged = False
    feasible: list[tuple[int, int, bool, float]] = []
    widths = tile_candidates(nx)
    if align_writeback:
        # The ordinary search has fixed interiors and a ragged last
        # tile. Align before checking its true cost and forced margins.
        widths = sorted({(w + 15) // 16 * 16 for w in widths}, reverse=True)
    for tile_nx in widths:
        wnx = tile_nx + 2 * halo
        if not periodic_x and wnx > nx:
            continue
        if wnx * (1 + 2 * halo) > cap:
            continue
        # ``band`` (edge_band): no tile's interior, widened by its halo,
        # may reach a forced domain's relaxation zone along an edge its
        # window does not reach -- tilestream.spec.edge_band_unowned.
        if not periodic_x and _spec.edge_band_unowned(nx, tile_nx, halo,
                                                      band):
            continue
        for tile_ny in tile_candidates(ny):
            wny = tile_ny + 2 * halo
            if not periodic_y and wny > ny:
                continue
            if wnx * wny > cap:
                continue
            if not periodic_y and _spec.edge_band_unowned(ny, tile_ny, halo,
                                                          band):
                continue
            ragged = (nx % tile_nx != 0) or (ny % tile_ny != 0)
            if ragged and not allow_ragged:
                saw_ragged = True
                continue
            if arena_fits is not None and not arena_fits(
                    ring_arena_fraction(nx, ny, tile_nx, tile_ny, halo)):
                continue
            feasible.append((tile_nx, tile_ny, ragged,
                             redundancy(nx, ny, tile_nx, tile_ny, halo)))
    if not feasible:
        return {"ragged_only": True} if saw_ragged else None

    # Two passes on purpose.  The band has to be measured against the BEST
    # redundancy, and a single pass that prunes against a running incumbent
    # measures it against whatever happened to be first -- which changes the
    # answer, because `_prefer` can replace the incumbent with a candidate
    # whose redundancy is slightly higher.
    floor = min(row[3] for row in feasible)
    best: dict | None = None
    for tile_nx, tile_ny, ragged, red in feasible:
        if red > floor * (1 + ARENA_TIE_BAND):
            continue
        cand = dict(tile_nx=tile_nx, tile_ny=tile_ny,
                    window_nx=tile_nx + 2 * halo, window_ny=tile_ny + 2 * halo,
                    ragged=ragged, redundancy=red,
                    arena_fraction=ring_arena_fraction(nx, ny, tile_nx,
                                                       tile_ny, halo),
                    ntiles_x=-(-nx // tile_nx), ntiles_y=-(-ny // tile_ny))
        if best is None or _prefer(cand, best, prefer_exact):
            best = cand
    return best


def _prefer(cand: dict, best: dict, prefer_exact: bool) -> bool:
    """Is ``cand`` a better tiling than ``best``?

    Both are already inside :data:`ARENA_TIE_BAND` of the lowest redundancy
    available -- :func:`_best_tile` filters on that first -- so what is left
    to decide is: a tile that DIVIDES the domain wins, then the smaller ring
    arena, then fewer tiles, then redundancy after all.

    Division is the primary tie-break rather than the arena because the
    arena model, accurate as it is against every plan ``rings.py`` has
    measured, has never been checked in the barely-ragged regime -- a
    trailing tile two cells short of the others.  Where a measurement exists
    the two rules agree; where none exists the rule that has been measured
    wins.  ``prefer_exact=False`` swaps them, which is worth about 3% of
    redundancy on an extent like 4098 whose divisor ladder has a hole in it.
    """
    if prefer_exact and cand["ragged"] != best["ragged"]:
        return best["ragged"]
    if abs(cand["arena_fraction"] - best["arena_fraction"]) > 1e-9:
        return cand["arena_fraction"] < best["arena_fraction"]
    cand_tiles = cand["ntiles_x"] * cand["ntiles_y"]
    best_tiles = best["ntiles_x"] * best["ntiles_y"]
    if cand_tiles != best_tiles:
        return cand_tiles < best_tiles
    return cand["redundancy"] < best["redundancy"]


def _largest_square_store(fp: Footprint, host_budget: int, nz: int) -> int:
    """Largest ``n`` whose full-domain store fits ``host_budget``."""
    lo, hi = 1, 2
    while fp.store_bytes(hi * hi * nz) <= host_budget:
        lo, hi = hi, hi * 2
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if fp.store_bytes(mid * mid * nz) <= host_budget:
            lo = mid
        else:
            hi = mid
    return lo


def largest_runnable_domain(machine: Machine, *, rung: str = "dry",
                            nz: int = 49, cfg_kwargs: dict | None = None,
                            **plan_kwargs) -> tuple[int, Plan | None]:
    """The largest square domain ``machine`` can run at ``rung``, and its plan.

    Bisection on a real :func:`plan` call rather than on an inequality, so
    every reported size is one the planner will actually accept -- including
    the tile-geometry and redundancy limits, which an inequality on bytes
    would miss.
    """
    cfg_kwargs = dict(cfg_kwargs or {})

    def ok(n: int) -> Plan | None:
        cfg = _config_for_rung(n, n, nz, rung, **cfg_kwargs)
        try:
            return plan(cfg, machine, rung=rung, **plan_kwargs)
        except CannotPlan:
            return None

    lo, hi = 16, 32
    if ok(lo) is None:
        return 0, None
    while ok(hi) is not None:
        lo, hi = hi, hi * 2
        if hi > 1 << 20:
            break
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if ok(mid) is not None:
            lo = mid
        else:
            hi = mid
    return lo, ok(lo)


#: Config overrides per rung, so the dry-run CLI and the tests can build a
#: config for a named rung without importing the benchmark.  ``test_gate`` is
#: the authority on which of these are bit-exact; this is only their shape.
#: ``ztop=20000`` is essential: the harness default is an 8 km top and
#: RRTMGP then pads past its own 128-layer limit and raises.
_MOIST = dict(moist=True, mp_physics=10, ztop=20000.0)
_FULL = dict(_MOIST, km_opt=4, sf_sfclay_physics=91, bl_pbl_physics=1,
             bldt=0.0, sf_surface_physics=2, ra_sw_physics=4,
             ra_lw_physics=4, radt_minutes=12.0, cu_physics=1,
             cudt_minutes=5.0)
RUNG_OVERRIDES: dict[str, dict] = {
    "dry": dict(),
    "moist": dict(_MOIST),
    "full": dict(_FULL),
    "full+mynn+noahmp": dict(_FULL, sf_sfclay_physics=5, bl_pbl_physics=5,
                             sf_surface_physics=4),
}


def _config_for_rung(nx: int, ny: int, nz: int, rung: str, **overrides):
    kwargs = dict(RUNG_OVERRIDES[rung])
    kwargs.update(overrides)
    return _harness.make_config(nx, ny, nz, **kwargs)


# --------------------------------------------------------------------------
# re-measuring the constants
# --------------------------------------------------------------------------

def measure_footprint(rung: str = "dry", sizes: Sequence[int] = (128, 256),
                      buffers: int = 3, nz: int = 49, warmup: int = 1,
                      report=print) -> Footprint:
    """Re-derive :data:`FOOTPRINTS`'s row for ``rung`` on THIS machine.

    Builds ``buffers`` states of each size in one process and reads
    ``cudaMemGetInfo`` after every one.  The split falls out of the
    arithmetic without any fitting: the marginal cost of buffers 2..k is the
    per-buffer cost, its slope across two sizes is ``bytes_per_cell``, its
    intercept is ``buffer_fixed``, and whatever the FIRST buffer cost above
    the marginal is the per-process fixed cost.

    ``warmup`` must be at least 1.  Kain-Fritsch's ``cumulus/w0avg`` and the
    radiation packer are allocated on first use, so a buffer that has never
    stepped is missing footprint that a running one has -- and radiation
    fires on ``itimestep == 1`` regardless of ``radt``, so one step is
    enough.  The driver's ``call_counts`` are printed to show it did.
    """
    import cupy as cp

    from tilestream import physics_inventory as physinv

    sizes = tuple(int(s) for s in sizes)
    if len(sizes) < 2:
        raise ValueError("two sizes are needed to separate the fixed part "
                         "from the per-cell part")

    def used() -> int:
        free, total = cp.cuda.runtime.memGetInfo()
        return total - free

    warm = cp.zeros(1024, dtype=cp.float64) + 1.0
    cp.cuda.runtime.deviceSynchronize()
    del warm
    cp.get_default_memory_pool().free_all_blocks()
    context = used()
    report(f"CUDA context before any model: {context / MIB:.0f} MiB "
           f"(shipped constant {CUDA_CONTEXT_BYTES / MIB:.0f} MiB)")
    if context > 1.5 * CUDA_CONTEXT_BYTES:
        report("  -- this reading is total-minus-free, so it includes every "
               "OTHER process on the card (a desktop compositor is ~1.5 GiB). "
               "The shipped constant was measured headless; Machine.detect "
               "budgets against FREE VRAM, so the difference is already out.")

    marginal: dict[int, float] = {}
    one_time: list[float] = []
    for n in sizes:
        cfg = _config_for_rung(n, n, nz, rung)
        keep = []
        deltas = []
        # Each size builds from a PRIVATE, empty pool.  A pool that already
        # holds free cached blocks it cannot return (they share a chunk with
        # a live block) cuts the new arrays from that slack with no device
        # allocation, and cudaMemGetInfo under-counts them: MEASURED 0.70 GiB
        # short on a 2.74 GiB dry build at 640^2 x49 (RTX 5090, 2026-10-09).
        # Under-counting here is an under-predicting row, a tile that OOMs.
        pool = cp.cuda.MemoryPool()
        with cp.cuda.using_allocator(pool.malloc):
            base = used()
            for _ in range(max(2, int(buffers))):
                state, drv = physinv.default_builder(cfg, 4242)
                if warmup:
                    _harness.run_steps(state, cfg, int(warmup))
                cp.cuda.runtime.deviceSynchronize()
                keep.append(state)
                now = used()
                deltas.append(now - base)
                base = now
        calls = dict(drv.call_counts) if drv is not None else {}
        marg = sum(deltas[1:]) / len(deltas[1:])
        marginal[n * n * nz] = marg
        one_time.append(deltas[0] - marg)
        report(f"  {rung} {n}^2 x {nz}: first buffer "
               f"{deltas[0] / MIB:.0f} MiB, then "
               f"{'/'.join(f'{d / MIB:.0f}' for d in deltas[1:])} MiB"
               f"   -> one-time {(deltas[0] - marg) / MIB:.0f} MiB"
               f"   physics fired {calls or '{}'}")
        del keep, state, drv
        pool.free_all_blocks()
        cp.get_default_memory_pool().free_all_blocks()

    (c0, m0), (c1, m1) = sorted(marginal.items())[:2]
    per_cell = (m1 - m0) / (c1 - c0)
    buffer_fixed = max(0.0, m0 - per_cell * c0)
    process_fixed = max(0.0, sum(one_time) / len(one_time))
    got = Footprint(rung, int(process_fixed), int(buffer_fixed), per_cell,
                    FOOTPRINTS[rung].store_bytes_per_cell, source="measured "
                    "here")
    shipped = FOOTPRINTS[rung]
    report(f"  measured: process {process_fixed / MIB:.0f} MiB, "
           f"buffer {buffer_fixed / MIB:.0f} MiB, {per_cell:.1f} B/cell")
    report(f"  shipped:  process {shipped.process_fixed_bytes / MIB:.0f} MiB, "
           f"buffer {shipped.buffer_fixed_bytes / MIB:.0f} MiB, "
           f"{shipped.bytes_per_cell:.1f} B/cell")
    return got


# --------------------------------------------------------------------------
# dry run
# --------------------------------------------------------------------------

#: The machines this module's table is quoted for.  ``(VRAM GiB, host GiB)``.
KNOWN_MACHINES: dict[str, tuple[float, float]] = {
    "5090": (32.0, 125.0),
    "4090": (24.0, 128.0),
    "5070": (12.0, 64.0),
}


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(
        prog="python -m tilestream.autoplan",
        description="print the tiling plan and the reasoning for it")
    ap.add_argument("--nx", type=int, default=2048)
    ap.add_argument("--ny", type=int, default=0, help="defaults to --nx")
    ap.add_argument("--nz", type=int, default=49)
    ap.add_argument("--rung", default="dry", choices=sorted(RUNG_OVERRIDES))
    ap.add_argument("--machine", default="", choices=[""] + sorted(KNOWN_MACHINES))
    ap.add_argument("--vram", type=float, default=0.0, help="GiB")
    ap.add_argument("--host", type=float, default=0.0, help="GiB")
    ap.add_argument("--detect", action="store_true",
                    help="read this machine instead of --vram/--host")
    ap.add_argument("--write-mode", default="ring", choices=("ring", "shadow"))
    ap.add_argument("--time-step-sound", type=int, default=4)
    ap.add_argument("--specified", action="store_true",
                    help="specified lateral boundaries (not periodic)")
    ap.add_argument("--table", action="store_true",
                    help="the machine x rung capacity table instead")
    ap.add_argument("--measure", action="store_true",
                    help="re-derive this rung's footprint on this machine")
    ap.add_argument("--measure-sizes", default="128,256")
    args = ap.parse_args(argv)

    if args.table:
        return _print_table()
    if args.measure:
        measure_footprint(args.rung,
                          [int(s) for s in args.measure_sizes.split(",")],
                          nz=args.nz)
        return 0

    if args.detect:
        machine = Machine.detect()
    elif args.machine:
        vram, host = KNOWN_MACHINES[args.machine]
        machine = Machine(int(vram * GIB), int(host * GIB),
                          name=f"RTX {args.machine}")
    elif args.vram and args.host:
        machine = Machine(int(args.vram * GIB), int(args.host * GIB),
                          name="specified")
    else:
        ap.error("give --detect, --machine, or both --vram and --host")

    ny = args.ny or args.nx
    overrides: dict[str, Any] = dict(time_step_sound=args.time_step_sound)
    if args.specified:
        overrides.update(periodic=False, specified=True)
    cfg = _config_for_rung(args.nx, ny, args.nz, args.rung, **overrides)
    try:
        print(plan(cfg, machine, write_mode=args.write_mode).explain())
    except CannotPlan as exc:
        print(f"CANNOT RUN  (binding resource: {exc.resource})\n\n  {exc}")
        return 2
    return 0


#: Reference domains for the capacity table.  1024^2 is where a dry domain
#: still fits resident on a big card and full physics already does not;
#: 4096^2 is past every card; 8192^2 is past every host store but one.
TABLE_DOMAINS = (1024, 2048, 4096, 8192)


def _print_table() -> int:
    """What each machine plans, at each rung, for a ladder of domains."""
    machines = [Machine(int(v * GIB), int(h * GIB), name=f"RTX {k}")
                for k, (v, h) in KNOWN_MACHINES.items()]
    rungs = ("dry", "full+mynn+noahmp")

    print("PLANS  (nz=49, time_step_sound=4 so halo=16, write_mode=ring)\n")
    print(f"{'machine':<10}{'rung':<18}{'domain':>10}{'decision':>10}"
          f"{'tile':>13}{'tiles':>8}{'buf':>5}{'redund':>8}"
          f"{'VRAM':>10}{'pinned host':>13}")
    for machine in machines:
        for rung in rungs:
            for n in TABLE_DOMAINS:
                cfg = _config_for_rung(n, n, 49, rung)
                try:
                    p = plan(cfg, machine, rung=rung)
                except CannotPlan as exc:
                    print(f"{machine.name:<10}{rung:<18}{f'{n}^2':>10}"
                          f"{'REFUSED':>10}   binding resource: {exc.resource}")
                    continue
                tile = (f"{p.tile_nx}x{p.tile_ny}" if p.mode == "tiled"
                        else "-")
                print(f"{machine.name:<10}{rung:<18}{f'{n}^2':>10}"
                      f"{p.mode:>10}{tile:>13}"
                      f"{(p.ntiles if p.mode == 'tiled' else 1):>8}"
                      f"{p.nbuffers:>5}{p.redundancy:>8.3f}"
                      f"{p.vram_bytes / GIB:>9.1f}G"
                      f"{p.host_bytes / GIB:>12.1f}G")

    print("\nCAPACITY  (largest square domain that plans at all)\n")
    print(f"{'machine':<10}{'rung':<18}{'largest resident':>18}"
          f"{'largest tiled':>16}{'tile':>12}{'buf':>5}{'redund':>8}"
          f"{'binding':>10}")
    for machine in machines:
        for rung in rungs:
            n, p = largest_runnable_domain(machine, rung=rung)
            resident = _largest_resident(FOOTPRINTS[rung], machine)
            if p is None:
                print(f"{machine.name:<10}{rung:<18}{'cannot run':>18}")
                continue
            # What actually stops it: ask the planner about one cell more and
            # read the resource off the refusal, rather than guessing.
            try:
                plan(_config_for_rung(n + 1, n + 1, 49, rung), machine,
                     rung=rung)
                binding = "?"
            except CannotPlan as exc:
                binding = exc.resource
            print(f"{machine.name:<10}{rung:<18}{f'{resident}^2':>18}"
                  f"{f'{n}^2':>16}{f'{p.tile_nx}x{p.tile_ny}':>12}"
                  f"{p.nbuffers:>5}{p.redundancy:>8.3f}{binding:>10}")
    return 0


def _largest_resident(fp: Footprint, machine: Machine, nz: int = 49) -> int:
    lo, hi = 1, 2
    budget = machine.vram_budget_bytes
    while fp.resident_bytes(hi * hi * nz) <= budget:
        lo, hi = hi, hi * 2
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if fp.resident_bytes(mid * mid * nz) <= budget:
            lo = mid
        else:
            hi = mid
    return lo


if __name__ == "__main__":
    raise SystemExit(main())
