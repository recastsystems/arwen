"""Itemize independent prepared radiation tile buffers without CUDA.

Both itemized radiation models reach this: RTE+RRTMGP through
:func:`standalone_rte_storage_bytes`, the legacy RRTMG port through its
own :func:`gpuwm.core.rrtmg_legacy.legacy_radiation_vram_bytes`, selected
by ``physics_compat.rrtmg_variant`` in
:meth:`PreparedTileMemory.radiation_storage_bytes` and named in
:meth:`PreparedTileMemory.terms` under ``basis``.  The paragraphs below
describe the RTE+RRTMGP arm, which is the one the probes were taken on.

The prepared factory executes RRTMGPRadiation without chunk_workspace.
Its finalized optics and Planck arrays therefore cannot be priced from the
fused shared-workspace inventory.  Every buffer below pays its own complete
LW+SW allocation set: CuPy keeps separate free arenas for separate compute
streams.  This deliberately forgoes both phase aliasing and cross-buffer
pool reuse.  The column-bounded loader and its retained last slab are also
inside the envelope.  No physics implementation or user setting is changed.

THE MODEL PRICES THE ROUTE, NOT ONE CONFIGURATION.  Every term below is
read off the experiment it is handed -- ``nz``, ``p_top``, ``column_chunk``
from the vertical and chunking, the resident and transient bytes from
:func:`gpuwm.core.preflight.estimate_domain` for whatever physics is
selected -- so it applies to any prepared single-root host-store run on the
RTE+RRTMGP solver.  It was first shipped behind a twelve-value config
fingerprint (Morrison, KF, YSU, nz 49, chunk 3125, ...), and every other
configuration on the same route silently kept the fused-inventory price,
measured 23 % low against this itemization at 980,000 cells with two
buffers (9.304 GiB itemized against 7.580 GiB fused, ENG-013).  The
fingerprint survives only as :func:`measured_anchor`, the configuration the
itemization was MEASURED against, for reports and tests -- never as a gate.

THE BUFFER IS PRICED AT THE WINDOW'S OWN SHAPE, NOT AT ``N x 1``.  Until
2.7.3 every buffer was itemized as an ``N x 1`` domain, ``N`` its column
count, on the argument that a one-row rectangle maximizes every horizontal
face and edge product and so bounds any rectangle of the same area.  It
does -- and for the terms that scale with the PERIMETER rather than the
area it bounds them by the perimeter of a rectangle no tiling can produce.
REPRODUCED on a user's 572x524x49 icon-eu forecast (Thompson, RTE+RRTMGP,
MYNN, Noah, six retained forcing intervals) with a pinned 250x250 tiling:
the 286x286 compute window is 81,796 columns, so the sizing rectangle was
81,796 x 1 with a perimeter 143x the window's, and its eager
``lbc_forcing_tables`` came to 9.03 GiB PER BUFFER against 0.06 GiB for the
window itself.  Two buffers of that, under the allocator headroom, put
20.8 GiB of forcing tables that no buffer allocates into the streamed
envelope, which read 38.96 GiB against a 17.43 GiB resident run -- a
streamed forecast priced at 2.2x the resident one, refused before fetch.

So a caller that knows the window (the pinned road, and the planner once
it has chosen a tile) passes ``shape=(window_nx, window_ny)`` and the
buffer is itemized at exactly that rectangle.  A caller that has only a
cell count (the planner's binary search over window sizes) gets
:meth:`PreparedTileMemory.sizing_shape`: the most elongated rectangle of
that area a tiling can LEGALLY produce -- no side narrower than the
smallest compute window, ``2 * halo + 1``, and none longer than the domain
plus its halo -- which still bounds every legal rectangle of that area on
every term, and does so by a perimeter a tiling can actually have.

MEASURED against the fix, 2026-09-10, test host A (RTX 5070 Ti, 15.51 GiB,
cupy 14.2.0 / CUDA 13), the same 572x524x49 icon-eu forecast on real
2026-09-10T12 data, per-process device memory read by nvidia-smi
(``compute-apps used_memory``: the process's whole device allocation,
CUDA context included) at 0.2 s:

* 250x250 tiles, nbuffers = 1: this model 8.89 GiB; measured peak 6.18 GiB
  (6,326 MiB, at the radiation call), steady 5.97 GiB, over 40 steps and
  four radiation calls.
* 250x250 tiles, nbuffers = 2 (the user's tiling): this model 15.54 GiB;
  measured peak 11.11 GiB (11,374 MiB, recurring at each radiation call),
  steady 7.83 GiB between calls, over 122 steps, no allocation failure.

So the corrected envelope brackets the run on both roads with 28-31 %
to spare, and the per-buffer radiation storage it carries is a real
transient (about 1.6 GiB per buffer measured against the 2.01 GiB priced
per 3,125-column chunk here).  The run the user asked for does reach
11.1 GiB on a card of this class, above the 10.69 GiB they had free; one
buffer of the same tile measured 6.2 GiB and is the remedy.
"""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field, replace
import math

from gpuwm.core import edge_store

GIB = 1024 ** 3

#: The offline child starts with a full device state. For the host store,
#: charge the larger of the build and stepping peaks, the build at most at
#: the card's budget (:meth:`PreparedTileMemory.build_card_bytes`). Other
#: stores retain the full state beside the tile buffers. Buffer calibration on an RTX
#: 5070 Ti, 735x696x49, NSSL 2-moment, Shin-Hong, Noah, RTE+RRTMGP.
#: CuPy pool sampled every 10 ms, device memory by memGetInfo:
#:
#: ==============================  ===========  ============  ==========
#: tiling                          itemized     measured      measured
#:                                 per buffer   per buffer    whole card
#: ==============================  ===========  ============  ==========
#: 105x116 + halo 16, 2 buffers     1.185 GB     1.135 GB      15.14 GB
#: 245x232 + halo 16, 1 buffer      4.151 GB     3.59 GB       16.46 GB
#: ==============================  ===========  ============  ==========
#:
#: (per buffer: its arrays at launch plus its share of the first radiation
#: call's growth; whole card: pool peak plus 0.61 GB outside the pool.)
#: The itemized buffer is 4 % and 16 % above the measured one, which is
#: the margin: the planner budget keeps its own headroom off the card, so
#: a second factor here would only shrink tiles that fit.  The prepared road's
#: own per-buffer radiation bound (1.86 GB here) and kernel local memory
#: (1.45 GiB on this card's profile, while everything outside the pool
#: measured 0.61 GB) are what made its price of this road wrong in the
#: other direction once the snapshot is counted.
SNAPSHOT_ROAD_SAFETY = 1.0

#: Kept free on the card for the small arrays of a build that goes through
#: host memory: only its large blocks are served from there.
BUILD_CARD_RESERVE_BYTES = 256 * 1024 ** 2


def with_child_forcing(domain, cfg):
    """Widen the external, qv-only tables and their optional outflow mirror."""
    from gpuwm.core.child_memory import child_forcing_words
    from gpuwm.ingest.lateral_outflow import storage_shapes

    words = child_forcing_words(cfg)
    tables = {"lbc_forcing_tables": (words,), **storage_shapes(cfg, words)}
    return replace(domain, items=tuple(
        replace(item, shape=tables[item.name])
        if item.name in tables and math.prod(tables[item.name]) > math.prod(item.shape)
        else item for item in domain.items))


def domain_of(exp, cfg):
    """The :class:`DomainConfig` in ``exp`` whose ``run`` IS ``cfg``.

    THE DOMAIN BEING PRICED, not the root.  A tree walk asks this module
    about every domain in turn (``gpuwm.core.streaming`` builds one
    footprint per node), and answering about ``exp.root`` priced a nest's
    buffers at the root's geometry, its boundary tables and its nesting.
    ``None`` when the config is not a domain of this experiment, which is
    the one case the itemization has nothing to say about.
    """
    for dc in getattr(exp, "domains", ()) or ():
        if dc.run is cfg or dc.run == cfg:
            return dc
    return None


def supported(exp, cfg, options) -> bool:
    """The route this module itemizes: a prepared streamed domain's buffers.

    The ROUTE condition, and nothing narrower (ENG-013): a domain of this
    experiment whose ``[tiles]`` is on, running a radiation model this
    module can itemize.  Both spectra are itemized --
    :func:`standalone_rte_storage_bytes` for RTE+RRTMGP and
    :func:`gpuwm.core.rrtmg_legacy.legacy_radiation_vram_bytes` for the
    legacy port, selected in :meth:`PreparedTileMemory.radiation_storage_bytes`
    -- and :meth:`PreparedTileMemory.terms` states which one priced the
    run under ``basis``.

    NOT A GATE ON ANYTHING UNMEASURED.  Four conditions this used to carry
    beyond the route -- ``cfg.specified``, a host store, CAM ozone, a
    follower window -- priced nothing and only sent the run back to the
    fused rung measured 23 % low, which is spent as window size and then
    fails in the allocator at the first radiation call.  Each is priced
    instead: the ozone and follower carriers through ``estimate_domain``'s
    own keywords, the device carrier store through
    :meth:`PreparedTileMemory.device_store_bytes`.

    ONE LIMIT REMAINS, and it names what it cannot price: a DOMAIN TREE.
    Every term of the fixed floor below is the PREPARED STORE's -- the
    column-bounded loader's initialization peak, its retained template
    slab -- and a nest inside a live tree has neither, so charging each
    nest a prepared loader floor would be an invented basis rather than a
    conservative one; the measurements this module reports were all taken
    on a single prepared root.  It also moves shipped tree admission
    decisions (MEASURED: with the tree arm on, the two-domain case
    tests/test_auto_admission.py:129 pins moves its ROOT from resident to
    streamed), and a tree's per-domain planner search re-runs this
    itemization per candidate window, which took plan review from seconds
    to minutes on the 4-to-16 domain searches.  Retire by measuring a
    streamed nest's actual per-buffer floor and splitting the prepared
    loader terms out of :meth:`PreparedTileMemory.fixed_terms`; the
    per-domain plumbing is already here (:func:`domain_of`, the model's
    ``domain``/``options`` fields), so the gate is this one clause.

    The conditions themselves live in :func:`route_decline`, which states
    each one in words instead of implying it, so a caller that only learns
    the itemization declined can still print what it declined on.
    """
    return route_decline(exp, cfg, options) is None


#: Radiation schemes besides RRTMG whose arrays are priced one by one and whose windows ran at their price:
#: RRTM longwave and Dudhia shortwave (1) and the older Goddard shortwave (2), listed in the window's inventory,
#: and Fu-Liou-Gu (7), whose columns :meth:`PreparedTileMemory.radiation_storage_bytes` adds. Goddard (5) keeps nearly
#: all it needs in its kernel's frame (:data:`gpuwm.core.preflight.GODDARD_BINARY32_FRAME`).
#: CAM (3) works on :data:`gpuwm.core.cam3_memory.TILE_WORKERS` columns at a time in a tile.
#: GFDL (99) works on fewer columns at a time where its workspace, one block of 732 MB, finds no room.
#:
#: Breakage this prevents: a scheme that is not here is priced by the fused rung, which knows neither its arrays nor
#: the stack of its kernels.  450 x 369 x 49 at 6.75 GiB on an RTX 5080 held 7,192 MiB with the older Goddard
#: shortwave, over its limit, and stopped for want of memory with Fu-Liou-Gu.
LISTED_RADIATION = frozenset((1, 2, 3, 5, 7, 99))


def _listed_main_domain(cfg, options) -> bool:
    """A main domain on these schemes that :func:`tilestream.autoplan.balanced_root_plan` lays out.

    Breakage this prevents: 200 x 160 x 129 on RRTM and Dudhia kept the fused rung, two buffers and 9.71 GiB in four
    tiles, and was refused on 8,000 MiB. Tilings set by hand and the strict modes keep that rung.
    """
    from gpuwm.config import radiation_scheme_ids
    from tilestream import autoplan
    schemes = set(radiation_scheme_ids(cfg)) - {0}
    return (bool(schemes) and schemes <= LISTED_RADIATION and getattr(options, "resident_context", None) is not None
            and autoplan.root_host_eligible(cfg, options))


def route_decline(exp, cfg, options) -> str | None:
    """The ROUTE condition of :func:`supported`, stated rather than implied.

    ``None`` when this run is on the route.  Otherwise the one phrase that
    says why it is not, so a caller that only knows the itemization
    declined can print what it declined on.  :func:`supported` is exactly
    this answer as a bool and :func:`decline_basis` is this answer plus the
    estimate term, so the three can never disagree about one configuration.
    """
    from gpuwm.config import radiation_scheme_ids
    if exp is None or domain_of(exp, cfg) is None:
        return ("this configuration is not a domain of the experiment being "
                "priced, which is the one case the itemization has nothing "
                "to say about")
    if len(exp.domains) != 1:
        return ("a domain tree keeps the empirical rung: every term of this "
                "model's fixed floor is the prepared store loader's, which a "
                "nest inside a live tree does not have, so charging one "
                "would be an invented basis rather than a conservative one")
    # ON THE ROUTE: [tiles] configured for this domain (mode on/auto).
    # A resident run has no prepared tile buffers to price and keeps
    # the resident estimate untouched.
    if not options.enabled:
        return ("[tiles] is off for this domain, so there are no prepared "
                "tile buffers to itemize and the resident estimate stands")
    # The implementation selector retains its default even when no
    # spectrum requests RRTMG. Only an active RRTMG spectrum allocates
    # the unfused radiation storage itemized below; other schemes keep
    # their own price. A single active spectrum is conservatively
    # charged both until the itemization is split by spectrum.
    if 4 not in radiation_scheme_ids(cfg) and not _listed_main_domain(cfg, options):
        return ("no active RRTMG spectrum, so this domain allocates none of "
                "the unfused radiation storage this model itemizes and keeps "
                "its own scheme's price")
    return None


def measured_anchor(exp, cfg, options) -> bool:
    """Is this the configuration the itemization was MEASURED against?

    The Sep08 prepared-store probes on the RTX 3080 (allocator peak,
    loader template, unfused LW+SW arrays -- see
    tests/test_prepared_tile_memory.py) were taken on exactly this
    configuration.  A report may say so; a test may pin it.  It is NOT a
    gate on :func:`supported`: gating the model on it left every other
    configuration on the fused-inventory price measured 23 % low (ENG-013).
    """
    from gpuwm.config import radiation_scheme_ids
    from gpuwm.physics_compat import RRTMG_VARIANT_RTE_RRTMGP, rrtmg_variant
    return bool(
        supported(exp, cfg, options)
        # The probes were taken on the single prepared RTE+RRTMGP root with
        # a host store; the itemization now reaches further than they do,
        # so the anchor keeps the shape it was MEASURED at.
        and cfg.specified and not cfg.nested and options.store == "host"
        and rrtmg_variant(cfg) == RRTMG_VARIANT_RTE_RRTMGP
        and options.follower_context is None
        and not getattr(options.radiation_context, "cam_ozone", False)
        and cfg.nz == 49 and 0.0 < exp.vertical.p_top <= 10000.0
        and exp.column_chunk == 3125
        and cfg.mp_physics == 10 and cfg.cu_physics == 1
        and cfg.bl_pbl_physics == 1 and cfg.sf_sfclay_physics == 91
        and cfg.sf_surface_physics == 2 and cfg.num_soil_layers == 4
        and radiation_scheme_ids(cfg) == (4, 4)
        and not cfg.use_adaptive_time_step)


def standalone_rte_storage_bytes(nz: int, columns: int, column_chunk: int,
                                 p_top: float) -> dict[str, int]:
    """Named storage of the actual workspace=None branch, without aliasing.

    Columns/upper profiles/metadata are already in estimate_domain. This
    prices the solver allocations beside them, keeping both spectra and an
    old Planck result simultaneously even where the actual code frees them.
    The old sources variable survives into SW and the next chunk's RHS.
    Partial-flux storage takes the largest non-folded tile (16 g-points),
    independent of the attached device; folded launches allocate none.
    This bound stays monotone across chunk tails and SM coverage thresholds.
    """
    from gpuwm.core.rrtmgp import (
        gas_table_shape, rrtmgp_above_model_layer_counts)

    c = min(int(columns), int(column_chunk))
    if c < 1:
        return {}
    ul, us = rrtmgp_above_model_layer_counts(p_top)
    nl, ns = nz + ul, nz + us
    lw, sw = gas_table_shape("lw"), gas_table_shape("sw")
    planck = c * lw.ngpt * (nl + nl + 1 + 1) * 4
    return {
        "lw/gas_tau": c * nl * lw.ngpt * 4,
        "lw/vmr": c * nl * (lw.ngas + 1) * 4,
        "lw/cloud_tau_ssa_g": 3 * c * nl * lw.nband * 4,
        "lw/col_dry": c * nl * 4,
        "lw/mcica_mask": c * nl * lw.ngpt,
        "lw/finalized_tau": c * nl * lw.ngpt * 4,
        "lw/planck_current": planck,
        # The previous chunk's sources are still bound while the new result
        # is constructed. Always charge both, including a one-chunk tile.
        "lw/planck_previous": planck,
        "lw/emiss_incident": 2 * c * lw.ngpt * 4,
        "lw/flux_up_dn": 2 * c * (nl + 1) * 4,
        "lw/partial_flux": 2 * 16 * c * (nl + 1) * 4,
        "lw/ozone_interp_log": c * nl * (8 + 4),
        "sw/gas_tau_ssa": 2 * c * ns * sw.ngpt * 4,
        "sw/vmr": c * ns * (sw.ngas + 1) * 4,
        "sw/cloud_tau_ssa_g": 3 * c * ns * sw.nband * 4,
        "sw/col_dry": c * ns * 4,
        "sw/mcica_mask": c * ns * sw.ngpt,
        "sw/finalized_tau_ssa_g": 3 * c * ns * sw.ngpt * 4,
        "sw/albedo_incident": 2 * c * sw.ngpt * 4,
        "sw/mu0_layers": c * ns * 4,
        "sw/flux_up_dn_dir": 3 * c * (ns + 1) * 4,
        "sw/partial_flux": 3 * 16 * c * (ns + 1) * 4,
        "sw/ozone_interp_log": c * ns * (8 + 4),
    }


@dataclass(frozen=True)
class PreparedTileMemory:
    """Monotone current-code envelope, suitable for planner inversion."""
    experiment: object = field(repr=False, compare=False)
    profile: object = field(repr=False, compare=False)
    forcing_intervals: int = 0
    _cache: dict = field(default_factory=dict, repr=False, compare=False)
    #: The domain being priced.  ``None`` keeps the historical meaning --
    #: the root -- for the direct constructions that predate the tree walk.
    domain: object = field(default=None, repr=False, compare=False)
    #: That domain's own ``[tiles]``.  It carries the radiation and
    #: follower contexts whose arrays this model now PRICES rather than
    #: declining to price, and the store road the carriers take.
    options: object = field(default=None, repr=False, compare=False)
    loader_budget_bytes: int | None = field(default=None, repr=False, compare=False)
    #: What the card may spend on building a child that is given back before
    #: its tile buffers (:attr:`snapshot_released`); the rest of that build
    #: goes through pinned host memory.  Set by the caller that knows the
    #: budget (:meth:`with_build_budget`).  ``None`` charges it all to the card.
    build_budget_bytes: int | None = field(default=None, repr=False, compare=False)
    # Offline children pay the CUDA driver allowance of the whole-domain
    # estimate once, regardless of the number of tile buffers.
    offline_non_pool_bytes: int = 0
    #: The most the card holds while a large-eddy nest is built (LesChildWorkspaceEstimate.construction_peak_bytes and
    #: the program's own CUDA context); zero for a nest whose build was not measured.
    offline_build_bytes: int = 0
    offline_tiles: int | None = None

    #: Where the windows' edge data lie (gpuwm.core.edge_store).
    edge_way: str = edge_store.DEFAULT
    writeback_bytes: int = 0
    #: Columns a buffer walks MYNN in at a time; ``None`` is the narrowest walk (resolve_mynn_tile_column_chunk).
    mynn_width: int | None = field(default=None, repr=False, compare=False)
    forcing_edges: tuple[int, int] | None = None
    #: The domain is kept in one piece and not cut into windows (gpuwm.core.root_tile_price.whole_estimate).
    kept_whole: bool = False
    #: Blocks a processor of the card walks Grell-Freitas in, inside the buffer's physics block; ``None``: outside it,
    #: all that stay resident (gpuwm.core.gfl_lanes).
    gf_blocks: int | None = field(default=None, repr=False, compare=False)

    def forcing_bank_bytes(self, nx, ny, nbuffers):
        """What the edge data hold on the card beside each buffer's own slot."""
        count = self.offline_tiles
        if (not self.snapshot_released or self.options.write_mode != "ring" or not self.cfg.specified
                or (count is not None and count <= nbuffers)
                or (count is None and not self.offline_non_pool_bytes)):
            return 0
        way = self.edge_way
        if count is None and way == edge_store.WINDOWS:
            way = edge_store.DOMAIN   # no layout, no windows to count
        return edge_store.card_bytes(way, self.cfg, nx, ny, self.forcing_edges or (2 * (count or 0),) * 2)

    def window_bands_bytes(self, nx, ny, *, sized=True) -> int:
        """What one window hands the next on the card (tilestream.window_bands), and what the windows put together
        for the whole domain (tilestream.whole_values)."""
        key = ("window_bands", nx, ny) if sized else "window_bands"
        if key not in self._cache:
            from tilestream import window_bands
            self._cache[key] = window_bands.price(self.cfg, self.halo, *((nx, ny) if sized else ()))
        together = "whole_values", int(nx) * int(ny)
        if together not in self._cache:
            from tilestream import whole_values
            self._cache[together] = whole_values.card_bytes(self.cfg, window_cells=int(self.cfg.nz) * together[1])
        return self._cache[key] + self._cache[together]

    def _bank_terms(self, nx, ny, nbuffers):
        """Keep the original fixed charge distinct from newly elected caches."""
        from tilestream.physics_inventory import _standalone_transfers
        size = self.forcing_bank_bytes(nx, ny, nbuffers)
        original = self.cfg.mp_physics == 18 and _standalone_transfers(self.cfg)
        return {"fixed/forcing_bank_bytes": size if original else 0,
                "optional/forcing_bank_bytes": 0 if original else size}

    def with_build_budget(self, budget) -> "PreparedTileMemory":
        """This model with the released child's build held to ``budget``."""
        return replace(self, build_budget_bytes=max(0, int(budget)))

    def with_mynn_width(self, width) -> "PreparedTileMemory":
        """This model with buffers that walk MYNN in pieces of ``width`` columns."""
        if width == self.mynn_width:
            return self
        return replace(self, mynn_width=width)    # What is priced already stays: the entries of buffers name the width.

    def with_gf_blocks(self, blocks) -> "PreparedTileMemory":
        """This model with buffers whose Grell-Freitas launch works in their physics block, ``blocks`` a processor."""
        return self if blocks == self.gf_blocks or not self.root_route else replace(self, gf_blocks=blocks)

    @property
    def domain_config(self):
        return self.experiment.root if self.domain is None else self.domain

    @property
    def cfg(self):
        return self.domain_config.run

    @property
    def nz(self):
        return self.cfg.nz

    @property
    def pool_headroom(self) -> float:
        """The forecast's measured pool margin (A163), the same number the
        resident envelope carries for this experiment."""
        from gpuwm.core import preflight as pf
        return pf.forecast_pool_headroom(
            dc.run for dc in self.experiment.domains)

    @property
    def cam_ozone(self) -> bool:
        """Does this domain carry the CAM ozone climatology's arrays?

        ``estimate_domain`` already derives the increment generically
        (``physics_array_shapes(..., cam_ozone=...)``), so declining to
        price it was one unpassed keyword rather than a missing model.
        """
        context = getattr(self.options, "radiation_context", None)
        return bool(getattr(context, "cam_ozone", False))

    @property
    def follower_slots(self) -> tuple:
        """The declared follower window carriers, priced as scratch planes."""
        context = getattr(self.options, "follower_context", None)
        return tuple(getattr(context, "slots", ()) or ())

    def piece(self, nx, ny):
        """This domain's configuration for a window of ``nx x ny``; the last one is kept, for one price asks it often."""
        from gpuwm.config import piece_of
        if self._cache.get("piece", (None,))[0] != (nx, ny):
            self._cache["piece"] = (nx, ny), piece_of(self.cfg, nx=nx, ny=ny)
        return self._cache["piece"][1]

    def _domain(self, nx, ny, *, tile_buffer=False):
        """``estimate_domain`` of this domain at ``nx x ny``.

        ``tile_buffer=True`` for a tile buffer: its MYNN workspace is its
        own, at the width a buffer walks
        (:func:`gpuwm.core.mynn_pbl_scratch.resolve_mynn_tile_column_chunk`,
        which :func:`gpuwm.core.streaming.prepared_tile_state_factory`
        gives every buffer it builds).  The loader template and slab are
        not buffers and keep the run's width.
        """
        from gpuwm.core import preflight as pf
        exp = self.experiment
        dc = replace(self.domain_config, run=self.piece(nx, ny))
        from gpuwm.core.mynn_pbl_scratch import mynn_pricing_rank_chunk
        walk = (mynn_pricing_rank_chunk(min(self.mynn_width, nx * ny))
                if tile_buffer and self.mynn_width else nullcontext())
        with walk:
            domain = pf.estimate_domain(
                dc, spec_bdy_width=exp.spec_bdy_width,
                n_lbc_intervals=self.forcing_intervals,
                p_top=exp.vertical.p_top, column_chunk=exp.column_chunk,
                cam_ozone=self.cam_ozone, follower_slots=self.follower_slots,
                tile_buffer=tile_buffer, store_slab=not tile_buffer)
        if tile_buffer and self.offline_non_pool_bytes:
            return with_child_forcing(domain, dc.run)
        return domain

    def fixed_terms(self):
        if "fixed" not in self._cache:
            from gpuwm.core import preflight as pf
            from gpuwm.ingest.prepared_store import default_slab_rows, maximum_slab_rows
            exp = self.experiment
            nx, ny = self.cfg.nx, self.cfg.ny
            fixed = {
                "k_tables_bytes": pf.k_distribution_bytes(),
                "physics_tables_bytes": pf.thompson_generation_coefficient_bytes(self.cfg),
                "cuda_context_bytes": self.profile.cuda_context_bytes,
                "local_memory_bytes": pf.kernel_local_memory_bytes(exp, profile=self.profile),
                "unmodelled_bytes": pf.ENVELOPE_UNMODELLED_BYTES,
            }
            # Fused gas tables keep the transposed copies as well. Both
            # streams use the same two cached GasTables instances.
            if self.paired_thompson or self.paired_moist:
                fixed["k_tables_bytes"] *= 2
            rows = default_slab_rows(nx, ny)
            template_rows = 1
            if self.loader_budget_bytes is not None:
                rows = maximum_slab_rows(nx, ny)
                # The last one-row slab retains the same height-invariant
                # template regardless of a lower runtime memory allowance.
                template_rows = 1
                tables = fixed["k_tables_bytes"] + fixed["physics_tables_bytes"]
                overhead = (fixed["cuda_context_bytes"] + fixed["local_memory_bytes"]
                            + fixed["unmodelled_bytes"] + self.device_store_bytes())

                def loader_price(height):
                    slab = self._domain(nx, height)
                    pool = slab.resident_bytes + slab.transient_bytes + tables
                    if self.root_route:
                        from gpuwm.core.root_tile_price import loader_bytes
                        return loader_bytes(self, pool, fixed)
                    return math.ceil(self.pool_headroom * pool) + overhead

                if loader_price(rows) > int(self.loader_budget_bytes):
                    lo, hi = 1, rows
                    while lo < hi:
                        mid = (lo + hi + 1) // 2
                        if loader_price(mid) <= int(self.loader_budget_bytes):
                            lo = mid
                        else:
                            hi = mid - 1
                    rows = lo
                    # If one row exceeds the allowance, keep its real price.
                    # The ordinary planner refusal then names that floor.
            template, slab = self._domain(nx, template_rows), self._domain(nx, rows)
            # Only the offline child has a full-size device build.
            fixed["resident_snapshot_bytes"] = int(
                getattr(self.options, "resident_snapshot_bytes", 0) or 0)
            fixed.update(loader_rows=rows, template_rows=template_rows,
                         template_resident_bytes=template.resident_bytes,
                         loader_pool_peak_bytes=slab.resident_bytes + slab.transient_bytes)
            self._cache["fixed"] = fixed
        return self._cache["fixed"]

    @property
    def paired_thompson(self):
        from gpuwm.core.thompson_tile_price import paired
        return paired(self)

    @property
    def paired_moist(self):
        from gpuwm.core.moist_tile_price import paired
        return paired(self)

    @property
    def root_route(self) -> bool:
        """An ordinary fast root on a host store, priced from its corrected ledger (gpuwm.core.root_tile_price)."""
        if "root_route" not in self._cache:
            from gpuwm.core.root_tile_price import applies
            self._cache["root_route"] = applies(self)
        return self._cache["root_route"]

    def _columns(self, window_cells):
        columns, rem = divmod(int(window_cells), self.nz)
        if rem or columns < 1:
            raise ValueError("a prepared tile must contain whole vertical columns")
        return columns

    @property
    def halo(self) -> int:
        """The halo the plan gives this domain's windows, in mass cells: with an adaptive clock that of the most
        acoustic steps the clock may take."""
        if "halo" not in self._cache:
            from gpuwm.core.streaming import OFF, halo_to_use
            self._cache["halo"] = halo_to_use(self.cfg, OFF if self.options is None else self.options)
        return self._cache["halo"]

    def sizing_shape(self, columns) -> tuple[int, int]:
        """The rectangle a buffer of ``columns`` is priced at when its shape
        is not known: the most elongated one a tiling can LEGALLY produce.

        Every compute window is a tile plus a halo on both sides of both
        axes, so no side is narrower than ``2 * halo + 1``; and a window is
        clamped inside a non-periodic domain or wraps a periodic one, so no
        side is longer than the domain's longer axis plus two halos.  Among
        rectangles of area ``N`` inside those limits the one with the
        longest perimeter -- the one that bounds every perimeter-scaled
        term for all of them -- puts one side at the lower limit, or, when
        that would make the other side too long, one side at the upper.
        Its area is at least ``N``, never less, so the per-cell terms are
        bounded too.  Monotone in ``N`` on every side, which is what the
        planner's binary inversion needs.

        A one-row ``N x 1`` rectangle was the sizing shape before this: see
        the module docstring for what its 143x perimeter did to a real
        user's envelope.
        """
        columns = int(columns)
        run = self.cfg
        lo = 2 * self.halo + 1
        hi = max(int(run.nx), int(run.ny)) + 2 * self.halo
        a = max(1, min(lo, math.isqrt(columns)))
        b = -(-columns // a)
        if b > hi:
            b = hi
            a = -(-columns // hi)
        return a, b

    def _shape_for(self, window_cells, shape):
        columns = self._columns(window_cells)
        if shape is None:
            return self.sizing_shape(columns)
        nx, ny = int(shape[0]), int(shape[1])
        if nx < 1 or ny < 1 or nx * ny != columns:
            raise ValueError(
                f"window shape {nx}x{ny} does not hold {columns} columns")
        return nx, ny

    def buffer_terms(self, window_cells, shape=None):
        """Itemized bytes of ONE tile buffer holding ``window_cells``.

        ``shape`` is the compute window ``(window_nx, window_ny)`` when the
        caller knows it, and the buffer is itemized at exactly that
        rectangle; without it the buffer is itemized at
        :meth:`sizing_shape`, which bounds every legal rectangle of that
        area.  Either way this is a sizing shape only, never an emitted or
        executed grid.
        """
        from gpuwm.config import piece_of
        from gpuwm.core import preflight as pf
        nx, ny = self._shape_for(window_cells, shape)
        # A sizing bound (no shape) and an exact window of the same rectangle
        # are different prices, so they never share a cache entry.
        key = (nx, ny, shape is None, self.mynn_width, self.gf_blocks)
        if key not in self._cache:
            exp = self.experiment
            corrected = self.root_route or self.nest_route      # these rows come from its own ledger below
            resident = transient = radiation = 0
            if not corrected:
                itemized = self._domain(nx, ny, tile_buffer=True)
                resident, transient = itemized.resident_bytes, itemized.transient_bytes
                radiation = self.radiation_storage_bytes(nx * ny)
            if not corrected and shape is None and nx != ny:
                # The sizing shape bounds a rectangle of either orientation.
                # Some state planes carry one more row than column (msfv and,
                # from 2.9.11, the stored MF_VX_INV plane msfv_inv, both
                # (ny + 1, nx)), so a window long in x outgrew the bound
                # itemized long in y (test_prepared_tile_memory, 256 x 44:
                # 364 B over).  Itemize the transpose too and keep each
                # term's larger value.
                turned = self._domain(ny, nx, tile_buffer=True)
                resident = max(resident, turned.resident_bytes)
                transient = max(transient, turned.transient_bytes)
            run = self.piece(nx, ny)
            work_exp = replace(exp, domains=(replace(self.domain_config, run=run),))
            work = "columns", nx, ny, bool(self.gf_blocks)
            if work not in self._cache:
                # With Grell-Freitas in the block nothing of it is beside. The ledger's price of a main domain, in windows
                # or whole, has room for its level fields (tests/test_root_tile_price.py has the readings).
                self._cache[work] = pf.column_workspace_bytes(work_exp, profile=self.profile) - (
                    pf.gf_column_workspace_bytes(work_exp, profile=self.profile) if self.gf_blocks else 0) - (
                    pf.cumulus_fields_bytes(work_exp) if self.root_route else 0)
            terms = {
                "resident_bytes": resident,
                "step_transient_bytes": transient,
                "radiation_named_storage_bytes": radiation,
                "column_workspace_bytes": self._cache[work],
            }
            if self.snapshot_road and not self.nest_route:
                call = self.least_radiation_call_bytes(nx * ny)
                beside = transient + terms["column_workspace_bytes"]
                if call > beside:
                    terms["radiation_call_bytes"] = call - beside
            if self.writeback_bytes:
                terms["writeback_bytes"] = self.writeback_bytes
            from gpuwm.core.streaming import nudging_of
            from tilestream.nudging_windows import buffer_bytes, nudged
            controls = nudging_of(self.cfg, self.options)
            if nudged(self.cfg, controls):
                terms["nudging_bytes"] = max(
                    buffer_bytes(piece_of(run, nx=a, ny=b), controls) for a, b in ((nx, ny), (ny, nx)))
            if corrected:
                from gpuwm.core import root_tile_price as root
                priced = [(a, b) for a, b in ((nx, ny), (ny, nx))[:1 if shape is not None or nx == ny else 2]]
                terms = max((root.adjusted(self, a, b, terms) for a, b in priced), key=lambda row: sum(row.values()))
            self._cache[key] = terms
        return self._cache[key]

    @property
    def nest_route(self) -> bool:
        """A fast nest in windows, priced from the ledger the main domains have (gpuwm.core.root_tile_price)."""
        if "nest_route" not in self._cache:
            from gpuwm.core.root_tile_price import applies_to_nest
            self._cache["nest_route"] = applies_to_nest(self)
        return self._cache["nest_route"]

    def radiation_storage_bytes(self, columns) -> int:
        """Per-buffer radiation storage of the model THIS domain selects.

        A two-row selection over pricing functions that already exist, not
        a per-model code path: ``rrtmg_variant`` picks the row.

        * RTE+RRTMGP -- :func:`standalone_rte_storage_bytes`, the solver's
          own unfused workspace=None storage.
        * legacy RRTMG -- :func:`gpuwm.core.rrtmg_legacy.
          legacy_radiation_vram_bytes`, the legacy port's own "peak
          transient device bytes of ONE adapter call", composed from the
          engines' pricing functions.  Called on the same basis
          :func:`gpuwm.core.preflight.estimate_experiment` already prices
          it on -- the engines' own column chunk, this profile's resident
          thread capacity -- so the two surfaces cannot disagree about one
          domain.

        Charging one solver's arrays as a bound on the other's would be an
        invented basis: nothing measures them against each other.
        """
        from gpuwm.config import radiation_scheme_ids
        from gpuwm.physics_compat import RRTMG_VARIANT_LEGACY, rrtmg_variant
        exp, cfg = self.experiment, self.cfg
        longwave, shortwave = radiation_scheme_ids(cfg)
        flg = 0
        if longwave == 7:
            from gpuwm.core.flg_radiation import flg_radiation_vram_bytes
            flg = flg_radiation_vram_bytes(int(columns), int(cfg.nz))
        if 4 not in (longwave, shortwave):
            # Every other listed scheme's columns are in the window's own inventory.
            return flg
        if rrtmg_variant(cfg) == RRTMG_VARIANT_LEGACY:
            from gpuwm.core.rrtmg_legacy import legacy_radiation_vram_bytes
            return flg + int(legacy_radiation_vram_bytes(
                ncol=int(columns), nz=int(cfg.nz), p_top=exp.vertical.p_top,
                column_chunk=None, longwave=longwave == 4, shortwave=shortwave == 4,
                resident_threads=(0 if self.profile is None
                                  else self.profile.resident_thread_capacity),
                aer_opt=int(getattr(cfg, "aer_opt", 0)),
                # The kernels this process will call: the fused ones hold none of the per-g-point slots, and on
                # the ordinary price a window of 211 x 246 columns was charged 2.2 GB for a call that held 0.4.
                fast=None))
        from gpuwm.core.shortwave_aerosol import storage_bytes
        return flg + int(sum(standalone_rte_storage_bytes(
            self.nz, columns, exp.column_chunk, exp.vertical.p_top).values())) + storage_bytes(
                cfg, exp.vertical.p_top, exp.column_chunk, columns)

    def least_radiation_call_bytes(self, columns: int) -> int:
        """What one legacy RRTMG call of a deep window holds at its narrowest chunk, else 0.

        The road's own readings are of windows whose radiation fits beside the step's work arrays. Above 107 levels
        the ordinary solver runs, and the call takes as much of a wave as the card can give, but at least this.
        """
        from gpuwm.config import radiation_scheme_ids
        from gpuwm.core.rrtmg_legacy import deep_column, legacy_least_call_bytes
        from gpuwm.physics_compat import RRTMG_VARIANT_LEGACY, rrtmg_variant
        longwave, shortwave = radiation_scheme_ids(self.cfg)
        if (not deep_column(self.nz) or 4 not in (longwave, shortwave)
                or rrtmg_variant(self.cfg) != RRTMG_VARIANT_LEGACY):
            return 0
        return legacy_least_call_bytes(
            ncol=int(columns), nz=int(self.nz), p_top=self.experiment.vertical.p_top,
            longwave=longwave == 4, shortwave=shortwave == 4,
            resident_threads=0 if self.profile is None else self.profile.resident_thread_capacity,
            aer_opt=int(getattr(self.cfg, "aer_opt", 0)), fast=None)

    @property
    def radiation_basis(self) -> str:
        """Which radiation model priced the buffer, for the refusal to print."""
        from gpuwm.config import radiation_scheme_ids
        from gpuwm.physics_compat import RRTMG_VARIANT_LEGACY, rrtmg_variant
        if self.paired_thompson:
            return "RTE+RRTMGP, fused paired LW and SW per independent Thompson buffer"
        if self.paired_moist:
            return "RTE+RRTMGP, fused paired LW and SW per independent moist buffer"
        cfg = self.cfg
        longwave, shortwave = radiation_scheme_ids(cfg)
        if 7 in (longwave, shortwave) and 4 not in (longwave, shortwave):
            return ("Fu-Liou-Gu, resident column workspace and packing storage"
                    if longwave == 7 else "SW-7 has no column call; selected LW storage is priced separately")
        name = ("legacy RRTMG, priced from its own adapter-call function"
                if rrtmg_variant(cfg) == RRTMG_VARIANT_LEGACY else
                "RTE+RRTMGP, priced from its own unfused solver storage")
        if longwave == 7:
            name += "; Fu-Liou-Gu resident column workspace and packing storage"
        if 1 in (longwave, shortwave):
            # A mixed selection (classic RRTM on one spectrum, RRTMG on the
            # other) keeps BOTH: the classic columns are priced inside
            # buffer/step_transient_bytes through
            # preflight.classic_rrtm_column_shapes, not dropped.
            name += ("; the classic RRTM spectrum's columns are inside "
                     "buffer/step_transient_bytes")
        return name

    def device_store_bytes(self) -> int:
        """The carrier store, when ``[tiles] store = 'device'`` keeps it here.

        A device store is the SAME tile buffers plus a full-domain carrier
        store that lives on the card instead of in pinned host RAM.  The
        per-cell carrier rate has one owner, ``tilestream.autoplan.
        Footprint.store_bytes``, and this reads it rather than restating
        it.  Zero on the host road, where the store is host RAM and
        :func:`gpuwm.core.streaming.streamed_envelope` already prices it.
        """
        if getattr(self.options, "store", "host") != "device":
            return 0
        from tilestream import autoplan

        cfg = self.cfg
        extra = {}
        if self.follower_slots:
            extra["follower_slots"] = self.follower_slots
        context = getattr(self.options, "radiation_context", None)
        if context is not None:
            extra["radiation_context"] = context
        fp = autoplan.footprint_for(cfg, **extra)
        return int(fp.store_bytes(int(cfg.nx) * int(cfg.ny) * int(cfg.nz)))

    @property
    def snapshot_road(self) -> bool:
        """True on the offline child's road: a whole-domain snapshot on the
        card (StreamingOptions.resident_snapshot_bytes), no prepared loader.
        """
        return bool(self.fixed_terms()["resident_snapshot_bytes"])

    @property
    def snapshot_released(self) -> bool:
        """True when the route gives the snapshot back before the buffers are
        built (StreamingOptions.snapshot_released).  The snapshot is then the
        BUILD's peak and the buffers sit beside the one-row template only.
        """
        return self.snapshot_road and bool(
            getattr(self.options, "snapshot_released", False))

    def _beside_buffers_bytes(self):
        """What stays on the card beside the buffers on the snapshot road."""
        fixed = self.fixed_terms()
        if self.snapshot_released:
            return fixed["template_resident_bytes"]
        return fixed["resident_snapshot_bytes"]

    @property
    def snapshot_local_bytes(self) -> int:
        """What the kernels' own stack takes beyond the context and the residual allowance.

        An estimate that names what a nest holds outside the pool has it. Without one the allowance has to hold it, and
        does not for every scheme and depth. On 84 processors the NSSL scheme takes 1.9 to 2.4 GB above 128 levels,
        Thompson's 1.3 GB from 80, Lin's 4.7 GB at any depth. 260 x 260 x 178 with NSSL was planned at 9.06 GiB with
        10.9 free, 260 x 260 x 128 with Thompson at 2.39 with 3.1 free, and both ran out of memory.
        """
        if self.offline_non_pool_bytes:
            return max(0, self.offline_non_pool_bytes - self.profile.cuda_context_bytes)
        fixed = self.fixed_terms()
        return max(0, fixed["local_memory_bytes"] - fixed["unmodelled_bytes"])

    def build_bytes(self):
        """The snapshot road's build peak: the whole child, no buffers yet.

        All of it, wherever it is held: :meth:`build_card_bytes` and
        :meth:`build_host_bytes` divide it between the card and the host.

        The whole child plus the slab its store is filled through
        (streaming.RESIDENT_BUNDLE_SLAB_ROWS rows, resident and transient),
        the CUDA context and the residual allowance.  MEASURED 2026-12-10 on
        an RTX 5070 Ti, the 735x696x49 child of SNAPSHOT_ROAD_SAFETY: pool
        peak 13,031,232,512 B while the store was filled (whole child
        12,260,538,880 B), 5,689,564,160 B once it was given back and two
        277x380 buffers were built.
        """
        from gpuwm.core.streaming import RESIDENT_BUNDLE_SLAB_ROWS
        fixed = self.fixed_terms()
        if "build_slab" not in self._cache:
            slab = self._domain(int(self.cfg.nx), RESIDENT_BUNDLE_SLAB_ROWS)
            self._cache["build_slab"] = slab.resident_bytes + slab.transient_bytes
        return (fixed["resident_snapshot_bytes"] + self._cache["build_slab"]
                + fixed["cuda_context_bytes"] + fixed["unmodelled_bytes"]
                + self.snapshot_local_bytes + self.device_store_bytes())

    def build_card_floor_bytes(self) -> int:
        """What the build needs on the card however much the host takes.

        The CUDA context, the residual allowance, the slab the store is
        filled through and a reserve for the small arrays.
        """
        return int(self.build_bytes() - self.fixed_terms()["resident_snapshot_bytes"]
                   + BUILD_CARD_RESERVE_BYTES)

    def build_card_bytes(self) -> int:
        """The build's share on the card: at most the budget, never under the floor.

        A build that fits the budget is all on the card, and so is every
        build whose budget is not known.
        """
        build = int(self.build_bytes())
        if self.build_budget_bytes is None or not self.snapshot_released:
            return build
        return min(build, max(int(self.build_budget_bytes),
                              self.build_card_floor_bytes()))

    def build_host_bytes(self) -> int:
        """The build's share in pinned host memory, zero when the card holds it.

        It is given back with the child, after the store is filled and
        before the ring arena is made: the host holds the store and this,
        then the store and the arena.
        """
        return int(self.build_bytes()) - self.build_card_bytes()

    def buffer_bytes(self, window_cells, shape=None):
        terms = self.buffer_terms(window_cells, shape)
        if self.snapshot_road and not self.nest_route:
            # MEASURED on that road (see SNAPSHOT_ROAD_SAFETY): a buffer's
            # radiation working set is inside its step transient and column
            # workspace; the unfused per-stream bound below is the prepared
            # store road's and doubled the buffer there.
            return sum(v for k, v in terms.items()
                       if k != "radiation_named_storage_bytes")
        return sum(terms.values())

    def _one_shared_workspace_bytes(self, nx: int, ny: int) -> int:
        """Audited bytes of SharedDycoreStateWorkspace + tile-chunk ScratchArena
        eliminated from each additional tile buffer when SharedTileWorkspaces
        is active. Strictly bounded above by the buffer's own resident_bytes."""
        from gpuwm.config import piece_of
        from gpuwm.core import preflight as pf
        from gpuwm.core.mynn_pbl_scratch import (
            mynn_pricing_resident_chunk, resolve_mynn_tile_column_chunk)
        key = ("shared_ws", int(nx), int(ny), self.mynn_width, self.gf_blocks)
        if key not in self._cache:
            run = piece_of(self.cfg, nx=int(nx), ny=int(ny))
            dom = replace(self.domain_config, run=run)
            dycore_b = int(pf.shared_dycore_state_workspace_bytes((dom,)))
            tile_chunk = resolve_mynn_tile_column_chunk(int(run.nz))
            with mynn_pricing_resident_chunk(tile_chunk):
                arena_b = int(pf.shared_scratch_arena_bytes((dom,)))
            itemized = self._domain(int(nx), int(ny), tile_buffer=True)
            scratch_cap = int(itemized.category_bytes("scratch"))
            # Credit only the arena-eligible scratch (capped at itemized scratch)
            # plus shared rebuilt dycore symbols — keeping step_transient_bytes
            # conservatively unshared as additional headroom.
            saved = min(arena_b, scratch_cap) + dycore_b
            self._cache[key] = max(0, min(saved, int(itemized.resident_bytes)))
        return self._cache[key]

    def shared_buffer_savings_bytes(self, window_cells, nbuffers, shape=None) -> int:
        """VRAM saved across ``nbuffers`` by sharing step-local ScratchArena and
        SharedDycoreStateWorkspace when ``streaming.attach`` activates it."""
        nb = int(nbuffers)
        if nb < 2 or not self.snapshot_road or self.device_store_bytes() > 0:
            return 0
        from gpuwm.core.streaming import shared_tile_workspace_enabled
        nx, ny = self._shape_for(window_cells, shape)
        store = str(getattr(self.options, "store", None) or "host")
        write_mode = str(getattr(self.options, "write_mode", None) or "ring")
        from tilestream import physics_inventory as _pi
        if int(getattr(self.cfg, "mp_physics", 0) or 0) != 18 or not _pi._standalone_transfers(self.cfg):
            # Other suites share their work arrays too.  Their price was fitted to readings of runs that did not, so
            # until a card has been read it counts no saving: a price that is too low ends a run in its first steps.
            return 0
        if not shared_tile_workspace_enabled(
                self.cfg, store=store, write_mode=write_mode,
                nbuffers=nb, window_cols=nx * ny):
            return 0
        per_extra = self._one_shared_workspace_bytes(nx, ny)
        if shape is None and nx != ny:
            # Sizing bound must never under-price either orientation.
            per_extra = min(per_extra, self._one_shared_workspace_bytes(ny, nx))
        return (nb - 1) * per_extra

    def buffers_bytes(self, window_cells, nbuffers, shape=None) -> int:
        """Total buffer storage for ``nbuffers`` windows, crediting shared
        step-local workspaces when active while keeping the shape-free bound
        monotone across the activation threshold."""
        nb = int(nbuffers)
        raw = nb * self.buffer_bytes(window_cells, shape)
        saved = self.shared_buffer_savings_bytes(window_cells, nb, shape)
        if saved <= 0:
            return raw
        total = raw - saved
        if shape is None:
            # Keep the shape-free bound strictly monotone non-decreasing across
            # SHARED_TILE_WORKSPACE_MIN_COLS so max_window_cells binary search
            # never sees a downward step at the threshold.
            from gpuwm.core.streaming import SHARED_TILE_WORKSPACE_MIN_COLS
            floor_key = ("shared_floor", nb, self.mynn_width, self.gf_blocks)
            if floor_key not in self._cache:
                self._cache[floor_key] = nb * self.buffer_bytes(
                    SHARED_TILE_WORKSPACE_MIN_COLS * self.nz, None)
            total = max(total, self._cache[floor_key])
        return total

    def vram_bytes(self, window_cells, nbuffers, shape=None):
        from gpuwm.core import preflight as pf
        fixed = self.fixed_terms()
        tables = fixed["k_tables_bytes"] + fixed["physics_tables_bytes"]
        bufs = self.buffers_bytes(window_cells, nbuffers, shape)
        if self.root_route:
            from gpuwm.core import root_tile_price as root
            return root.vram_bytes(self, bufs, *self._shape_for(window_cells, shape), nbuffers=int(nbuffers),
                                   sized=shape is not None)
        window = self._shape_for(window_cells, shape)
        bands = self.window_bands_bytes(*window, sized=shape is not None)
        if self.snapshot_road:
            if self.nest_route:             # the bands are among its shared terms
                from gpuwm.core.root_tile_price import nest_pool_bytes
                pool = nest_pool_bytes(self, bufs, *window, int(nbuffers), sized=shape is not None)
            else:
                pool = (math.ceil(SNAPSHOT_ROAD_SAFETY * (bufs + tables)) + bands
                        + self.forcing_bank_bytes(*window, nbuffers) + self._beside_buffers_bytes())
            stepping = (pool + self.snapshot_local_bytes
                    + fixed["cuda_context_bytes"] + fixed["unmodelled_bytes"]
                    + self.device_store_bytes())
            if self.snapshot_released:
                return max(stepping, self.build_card_bytes())
            return stepping
        pool = (bufs + bands
                + fixed["template_resident_bytes"] + tables)
        pool = max(pool, fixed["loader_pool_peak_bytes"] + tables)
        return (math.ceil(self.pool_headroom * pool)
                + fixed["cuda_context_bytes"] + fixed["local_memory_bytes"]
                + fixed["unmodelled_bytes"] + self.device_store_bytes()
                + fixed["resident_snapshot_bytes"])

    def terms(self, window_cells, nbuffers, shape=None):
        """Every term of :meth:`vram_bytes`, named, in the order they add up.

        The arithmetic a refusal prints: a reader holding a screenshot of
        it can check the total with a calculator and see which term the
        tile can move (the buffers) and which it cannot (the floors).
        Byte-valued entries end in ``_bytes``; the rest are labels.
        """
        from gpuwm.core import preflight as pf
        from gpuwm.core import root_tile_price as root
        nx, ny = self._shape_for(window_cells, shape)
        columns = nx * ny
        exp = self.experiment
        run = self.cfg
        fixed = self.fixed_terms()
        buffer = self.buffer_terms(window_cells, shape)
        per_buffer = self.buffer_bytes(window_cells, shape)
        nbuffers = int(nbuffers)
        bands = self.window_bands_bytes(nx, ny, sized=shape is not None)
        if self.snapshot_road:
            spilled = self.build_host_bytes() if self.snapshot_released else 0
            return {
                "domain": f"{int(run.nx)}x{int(run.ny)}x{int(run.nz)}",
                "grid": f"d{int(getattr(self.domain_config, 'grid_id', 1)):02d}",
                "basis": (("offline child: whole-domain snapshot built on the card, "
                           + ("what the card cannot hold of it in host memory, "
                              if spilled else "")
                           + "released before the tile buffers; buffers beside "
                           "a one-row template, measured road")
                          if self.snapshot_released else
                          ("offline child: whole-domain snapshot on the card "
                           "plus tile buffers, measured road")),
                "window": f"{nx}x{ny}x{int(run.nz)} = {columns:,} columns",
                "fixed/resident_snapshot_bytes": fixed["resident_snapshot_bytes"],
                **({"fixed/window_bands_bytes": bands} if bands else {}),
                **({"fixed/local_memory_bytes": self.snapshot_local_bytes,
                    **self._bank_terms(nx, ny, nbuffers)}
                   if self.offline_non_pool_bytes or self.offline_tiles is not None or self.snapshot_local_bytes else {}),
                **({"fixed/template_resident_bytes": fixed["template_resident_bytes"],
                    "build_bytes": self.build_bytes()}
                   if self.snapshot_released else {}),
                **({"build/card_bytes": self.build_card_bytes(),
                    "build/host_bytes": spilled} if spilled else {}),
                "buffer/resident_bytes": buffer["resident_bytes"],
                "buffer/step_transient_bytes": buffer["step_transient_bytes"],
                "buffer/column_workspace_bytes": buffer["column_workspace_bytes"],
                **({"buffer/radiation_named_storage_bytes": buffer["radiation_named_storage_bytes"],
                    **{"buffer/" + k: v for k, v in buffer.items() if k.endswith("_adjustment_bytes")}}
                   if self.nest_route else {}),
                "buffer/total_bytes": per_buffer,
                "buffers": f"{nbuffers} x {per_buffer / GIB:.3f} GiB",
                "buffers_bytes": self.buffers_bytes(window_cells, nbuffers, shape),
                **({"buffers/shared_saved_bytes": (nbuffers * per_buffer
                    - self.buffers_bytes(window_cells, nbuffers, shape))}
                   if self.buffers_bytes(window_cells, nbuffers, shape) < nbuffers * per_buffer
                   else {}),
                "fixed/k_tables_bytes": fixed["k_tables_bytes"],
                "fixed/physics_tables_bytes": fixed["physics_tables_bytes"],
                **({**{"fixed/" + name: value for name, value in root.shared_terms(
                        self, nx, ny, nbuffers=nbuffers, sized=shape is not None).items() if name != "forcing_bank_bytes"},
                    "pool_with_headroom_bytes": root.nest_pool_bytes(
                        self, self.buffers_bytes(window_cells, nbuffers, shape), nx, ny, nbuffers, sized=shape is not None),
                    "safety": f"x {1 + root.LISTED_SPARE_SHARE:.3f} on all the pool gives out, for what it keeps beside that"}
                   if self.nest_route else
                   {"safety": f"x {SNAPSHOT_ROAD_SAFETY:.2f} on buffers and tables"}),
                "fixed/cuda_context_bytes": fixed["cuda_context_bytes"],
                "fixed/unmodelled_bytes": fixed["unmodelled_bytes"],
                "store/device_carrier_bytes": self.device_store_bytes(),
                "radiation_transient_bytes": 0,
                "vram_bytes": int(self.vram_bytes(window_cells, nbuffers, shape)),
            }
        chunk = exp.column_chunk
        if self.paired_thompson or self.paired_moist:
            from gpuwm.core.rrtmgp import FUSED_FAST_COLUMN_CHUNK
            chunk = FUSED_FAST_COLUMN_CHUNK
        buffers = nbuffers * per_buffer
        tables = fixed["k_tables_bytes"] + fixed["physics_tables_bytes"]
        pool = buffers + fixed["template_resident_bytes"] + tables
        loader_peak = fixed["loader_pool_peak_bytes"] + tables
        shared, outside = {}, None
        if self.root_route:
            shared = root.shared_terms(self, nx, ny, nbuffers=nbuffers, sized=shape is not None)
            outside = root.card_terms(self)
        elif bands:
            shared = {"window_bands_bytes": bands}
        pool += sum(shared.values())
        pool_priced = max(pool, loader_peak)
        pool_with_headroom = (math.ceil(self.pool_headroom * pool_priced) if outside is None
                              else root.held_bytes(self, pool_priced, nbuffers))
        itemized = (self._domain(nx, ny, tile_buffer=True) if outside is None else root.itemize(self, nx, ny))
        return {
            "domain": f"{int(run.nx)}x{int(run.ny)}x{int(run.nz)}",
            # WHICH domain: a tree walk prices one footprint per node and
            # every one of them reports a "domain" shape.
            "grid": f"d{int(getattr(self.domain_config, 'grid_id', 1)):02d}",
            "basis": self.radiation_basis,
            "window": (f"{nx}x{ny}x{int(run.nz)} = {columns:,} columns"
                       + ("" if shape is not None else
                          " (sizing rectangle; the window's shape was not given)")),
            "buffer/state_bytes": itemized.category_bytes("state"),
            "buffer/physics_bytes": itemized.category_bytes("physics"),
            "buffer/scratch_bytes": itemized.category_bytes("scratch"),
            "buffer/lbc_bytes": (itemized.category_bytes("lbc")
                                 + itemized.category_bytes("nest")),
            "buffer/diagnostic_bytes": itemized.category_bytes("diagnostic"),
            "buffer/step_transient_bytes": buffer["step_transient_bytes"],
            "buffer/radiation_named_storage_bytes": buffer["radiation_named_storage_bytes"],
            "buffer/column_workspace_bytes": buffer["column_workspace_bytes"],
            **{"buffer/" + k: v for k, v in buffer.items() if k.endswith("_adjustment_bytes")},
            "buffer/total_bytes": per_buffer,
            "buffer/per_column_bytes": per_buffer // columns,
            "buffers": f"{nbuffers} x {per_buffer / GIB:.3f} GiB",
            "buffers_bytes": buffers,
            "fixed/template_resident_bytes": fixed["template_resident_bytes"],
            "fixed/k_tables_bytes": fixed["k_tables_bytes"],
            "fixed/physics_tables_bytes": fixed["physics_tables_bytes"],
            **{"fixed/" + name: value for name, value in shared.items()},
            "fixed/loader_pool_peak_bytes": fixed["loader_pool_peak_bytes"],
            "pool_bytes": pool_priced,
            "pool_basis": ("the buffers plus the retained template and the k-tables"
                           if pool >= loader_peak else
                           f"the {fixed['loader_rows']}-row loader's initialization "
                           "peak, which is larger than the buffers"),
            "pool_headroom": (f"x {self.pool_headroom:.2f}" if outside is None
                              else f"what the pool keeps beside it, {(pool_with_headroom - pool_priced) / GIB:.2f} GiB"),
            "pool_with_headroom_bytes": pool_with_headroom,
            "fixed/cuda_context_bytes": fixed["cuda_context_bytes"],
            "fixed/local_memory_bytes": fixed["local_memory_bytes"],
            **({"fixed/unmodelled_bytes": fixed["unmodelled_bytes"]} if outside is None else outside),
            "store/device_carrier_bytes": self.device_store_bytes(),
            "radiation_chunk_columns": min(columns, int(chunk)),
            "radiation_transient_bytes": 0,
            "vram_bytes": int(self.vram_bytes(window_cells, nbuffers, shape)),
        }

    @property
    def process_overhead_bytes(self):
        from gpuwm.core import preflight as pf
        f = self.fixed_terms()
        if self.nest_route:
            from gpuwm.core.root_tile_price import nest_pool_bytes
            return (nest_pool_bytes(self, 0, 0, 0, 1) + f["cuda_context_bytes"] + self.snapshot_local_bytes
                    + f["unmodelled_bytes"])
        if self.snapshot_road:
            return (math.ceil(SNAPSHOT_ROAD_SAFETY * (
                        f["k_tables_bytes"] + f["physics_tables_bytes"]))
                    + self._beside_buffers_bytes() + f["cuda_context_bytes"]
                    + self.snapshot_local_bytes
                    + f["unmodelled_bytes"])
        if self.root_route:
            from gpuwm.core import root_tile_price as root
            return root.vram_bytes(self, 0, 0, 0)
        return (math.ceil(self.pool_headroom * (
                    f["template_resident_bytes"] + f["k_tables_bytes"]
                    + f["physics_tables_bytes"]))
                + f["cuda_context_bytes"] + f["local_memory_bytes"]
                + f["unmodelled_bytes"] + f["resident_snapshot_bytes"])

    def max_window_cells(self, nbuffers, budget):
        # Binary search over the shape-free BOUND (sizing_shape), which is
        # monotone in the column count; the planner then prices the tile it
        # chose at that tile's own window, and the exact rectangle never
        # costs more than the bound that admitted it.
        lo, hi = 0, 1
        while self.vram_bytes(hi * self.nz, nbuffers) <= budget:
            lo, hi = hi, hi * 2
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if self.vram_bytes(mid * self.nz, nbuffers) <= budget:
                lo = mid
            else:
                hi = mid
        return lo * self.nz


def decline_basis(cfg, options, *, estimate=None) -> str | None:
    """Why the itemization declined to price this run, in one phrase.

    ``None`` when it did NOT decline, so a caller reads this exactly the
    way it reads :func:`for_options`: a string here and ``None`` there are
    the same answer said two ways, and there is no configuration for which
    :func:`for_options` returns ``None`` and this returns ``None`` too.

    EVERY decline is stated here, including the one that used to be
    silent.  ``estimate is None`` means no resolved forcing schedule was
    supplied, and the retained boundary count is a term of the fixed floor
    -- assuming a GFS cadence for an HRRR/RAP run or a differently
    retained archive would be an invented basis, so the run keeps the
    fused rung price.  It was previously a bare ``return None`` with the
    reason only in a comment, which left the plan review's own basis line
    unable to say which model priced the run or why.
    """
    context = getattr(options, "resident_context", None)
    exp = None if context is None else context.experiment
    off_route = route_decline(exp, cfg, options)
    if off_route is not None:
        return off_route
    if estimate is None:
        return ("no resident estimate was supplied, so the resolved forcing "
                "schedule this model prices its retained boundary tables "
                "from is unknown; assuming a cadence would be an invented "
                "basis, so the fused rung price stands")
    return None


def released_child_build(cfg, options, *, profile=None, estimate=None, machine=None):
    """The build model of an offline child whose tiles a measured rung prices.

    The build is the same whatever the radiation: the whole child on the
    card, then its store filled through a slab.  ``None`` for a child that is
    not given back, or whose experiment or estimate was not supplied.
    """
    exp = getattr(getattr(options, "resident_context", None), "experiment", None)
    if (exp is None or estimate is None or len(exp.domains) != 1
            or not getattr(options, "snapshot_released", False)):
        return None
    return _model(exp, cfg, options, profile, estimate, machine)


def _model(exp, cfg, options, profile, estimate, machine):
    from gpuwm.core import preflight as pf
    from gpuwm.core.child_price_terms import with_known_prices
    # THE DOMAIN BEING PRICED and ITS OWN [tiles], so a tree walk itemizes
    # each streamed domain at its own geometry, boundary tables, radiation
    # context and follower carriers instead of the root's.
    budget = getattr(options, "vram_budget_bytes", None)
    if budget is None and machine is not None:
        # The loader's slab is a floor under every window, so it is sized to what the plan may spend. Sized to the card
        # less the margin alone it stood above the plan's 8 % from 6.3 GiB on, and a 2000 x 1600 domain that ran on
        # 8 and on 12 GB was refused on 9 to 11.
        budget = max(0, min(int(machine.vram_bytes) - pf.EXTERNAL_MARGIN_BYTES, int(machine.vram_budget_bytes)))
    profile = profile or pf.MEASURED_LOCAL_MEMORY_PROFILE
    build = int(getattr(estimate, "construction_peak_bytes", 0)) if options.resident_snapshot_bytes else 0
    if build:                   # it was read without the CUDA context of the program itself
        build += profile.cuda_context_bytes - pf.CONTEXT_RUNTIME_GROWTH_BYTES
    return with_known_prices(PreparedTileMemory(
        exp, profile, estimate.retained_forcing_intervals, domain=domain_of(exp, cfg), options=options,
        loader_budget_bytes=budget,
        offline_non_pool_bytes=(
            int(estimate.non_pool_device_bytes)
            if getattr(estimate, "offline_workspace", False) and options.resident_snapshot_bytes else 0),
        offline_build_bytes=build))


def for_options(cfg, options, *, profile=None, estimate=None, machine=None):
    """Return an inventoried-contract model, otherwise retain old pricing.

    Every ``None`` return states its basis through :func:`decline_basis`;
    none of them is silent.
    """
    context = getattr(options, "resident_context", None)
    exp = None if context is None else context.experiment
    if decline_basis(cfg, options, estimate=estimate) is not None:
        return None
    return _model(exp, cfg, options, profile, estimate, machine)
