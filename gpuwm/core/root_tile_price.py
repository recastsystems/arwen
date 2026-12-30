"""What a prepared root in tiles holds on the card, for the suites without a price of their own.

The itemized ledger names every slot a configuration can take, each beside the others. A fast run puts much of it in
one place: the boundary layer's work, the land scheme's work and the radiation's arrays follow each other in one block
of a stream, and the packed scalar step keeps no field copies of its own. The ledger also left out what the fused steps
and the boundary bank hold. This module corrects those rows by name, for the runs :func:`applies` names; every other
run keeps the ledger as it stands. Measured on an RTX 5070 Ti and an RTX 5090, 29 Dec 2026
(tests/test_root_tile_price.py holds the readings).
"""
from __future__ import annotations

import math
from dataclasses import replace

#: What the pool keeps beside what it has given out, at its highest: up to this share of a small run and up to
#: :data:`POOL_SPARE_BYTES` of a large one.
POOL_SPARE_SHARE = 0.18
POOL_SPARE_BYTES = 1280 << 20
#: The same share where every live block was read by its name (:func:`listed`) and each buffer is charged its own blocks:
#: eighteen runs held from 7 % under to 5 % over that sum (tests/test_nest_window_price.py).
LISTED_SPARE_SHARE = 0.055
#: And with one buffer of a main domain with MYNN, whatever its suite: eight runs were priced 1 to 6 % above what the
#: card held with this share and 8 to 14 % above with the share of two buffers (tests/test_root_tile_price.py).
ONE_BUFFER_SPARE_SHARE = 0.055
#: Kernel code, graphs and small device words beside the context and the kernels' stack.
CODE_BYTES = 240 << 20
#: Small arrays of a buffer the ledger has no row for.
SMALL_BYTES = 96 << 20

#: Columns of a deep domain whose ordinary radiation solve a plan leaves room for. The run takes more at once where the
#: card has more to give, and fewer where it has less.
DEEP_RADIATION_COLUMNS = 512

#: Fields only a step without physics makes.
_BARE_STEP = ("adv_ru", "adv_rv", "adv_rw")
#: Work arrays the fused steps of a window keep in registers: no list of live blocks has one, between steps or in a
#: radiation call. The first row holds for both schemes.
_IN_REGISTERS = (
    "acoustic_a", "acoustic_alpha", "acoustic_c2a", "acoustic_cqu", "acoustic_cqv", "acoustic_cqw", "acoustic_gamma",
    "acoustic_th_pp_old", "diff1_theta_work", "diff6_m", "diff6_x", "diff6_y", "diff6_z", "moist_rq_t", "mp_dz8w",
    "mp_pii", "mp_th", "mp_z8w", "pd_fxc", "pd_fxl", "pd_fyc", "pd_fyl", "pd_fzc", "pd_fzl", "physics_prep_layer",
    "refl_t", "rk_ru", "rk_ru_m", "rk_rv", "rk_rv_m", "rk_ww", "rk_ww_m", "smag_ru", "smag_rv")
_IN_REGISTERS_OF = {
    18: ("da_nssl_rho", "da_nssl_t", "mp_rho", "pd_divlow", "physics_qtot"),
    8: ("smag_kh", "smag_rth", "smag_rw", "mp_thompson_frozen_reference_density", "mp_thompson_graupel_melt_marker",
        "mp_thompson_graupel_number_shadow", "mp_thompson_rain_reference_density", "mp_thompson_snow_melt_marker",
        "mp_thompson_snow_velocity_boost", "mp_thompson_temperature")}
#: The same, by the beginning of the name: the mixing's tendency of each water class.
_IN_REGISTERS_EACH = ("smag_rq", "smag_rn")
#: Thompson's lookup tables in single precision, beside the tables the ledger counts: mp 8 copies one bin of the nuclei
#: axis, the aerosol-aware scheme the whole axis. Read as 58 and 179 MiB on 29 Dec 2026.
THOMPSON_SINGLE_TABLES = 60 << 20
AEROSOL_SINGLE_TABLES = 180 << 20
#: Three pieces of 16 MiB that rows on their way to system memory are packed in.
PACKING_BYTES = 48 << 20
#: Copies the packed scalar step does not make.
_PACKED_SCALARS = ("moist_pd_q0", "lbc_qv_held", "lbc_nwfa_held", "lbc_nifa_held")


def applies(model) -> bool:
    """Whether ``model`` prices a root on a host store whose steps are the ordinary fast ones."""
    cfg, options = model.cfg, model.options
    if getattr(options, "resident_snapshot_bytes", 0) or not cfg.specified or cfg.nested:
        return False
    return _ordinary_fast(model)


def applies_to_nest(model) -> bool:
    """Whether ``model`` prices a nest whose windows take the ordinary fast steps of a suite that was read."""
    if (not model.snapshot_released or not model.offline_non_pool_bytes
            or getattr(model.options, "write_mode", None) != "ring" or not _listed_suite(model.cfg)):
        return False
    return _ordinary_fast(model)


def listed(model) -> bool:
    """Whether ``model`` prices windows, or a whole main domain, of a suite whose live blocks were all read by name."""
    run = _beside_chemistry(model.cfg) if model.kept_whole else model.cfg
    return _listed_suite(run) and (model.root_route or model.nest_route)


def _ordinary_fast(model) -> bool:
    if (getattr(model.options, "store", "host") != "host" or getattr(model.profile, "backend", None) != "cuda"
            or model.follower_slots or not model.cfg.moist):
        return False
    from gpuwm.core import regional_speed as speed
    return (speed.fast_defaults_active() and speed._mode_now() == "fast" and not speed.wrf_exact_requested()
            and not speed._adjoint_attached())


def itemize(model, nx, ny):
    """The buffer's ledger with the fused steps' planes and the forcing of every carried species in it."""
    from gpuwm.core import arwen_plus
    from gpuwm.core.prepared_tile_memory import with_child_forcing
    run = model.piece(nx, ny)
    with arwen_plus.priced_for(model.experiment):
        return with_child_forcing(model._domain(nx, ny, tile_buffer=True), run)


def _block(run, items):
    """``(rows the block replaces, the widest of its tenants)``: the boundary layer's work and the land scheme's."""
    from gpuwm.core import mynn_pbl_scratch as mynn, ruc_memory as ruc
    replaced = widest = 0
    zero = items.get(mynn.SLOT_ZERO_FACE)
    if zero is not None and zero.shape[0] % (run.nz + 1) == 0:
        width, version = zero.shape[0] // (run.nz + 1), run.bl_mynn_version
        # What the ledger lists of them: a fast run names fewer slots than the registry declares.
        listed = sum(items[slot].nbytes for slot in mynn.mynn_pbl_scratch_shapes(width, run.nz, bl_mynn_version=version)
                     if slot in items and slot != mynn.SLOT_GSD41_DIAGNOSTICS)
        replaced += listed - zero.nbytes
        widest = mynn.mynn_pbl_borrowed_bytes(width, run.nz, bl_mynn_version=version)[1]
    work = items.get("ruc/sfctmp_workspace")
    if work is not None:
        columns = run.nx * run.ny
        _, words = ruc.sfctmp_scratch_layout(columns, run.num_soil_layers)
        driver = items.get("ruc/driver_workspace")
        replaced += work.nbytes + (driver.nbytes if driver is not None else 0)
        widest = max(widest, 4 * words + ruc.allocation_bytes(
            ruc.sfctmp_output_allocations(columns, run.num_soil_layers)))
    return replaced, widest


def physics_block(model, nx, ny) -> int:
    """The physics block of one buffer of ``nx x ny``: its widest tenant, which "step_transient_bytes" has in it."""
    adjusted(model, nx, ny, {})
    return int(model._cache["ledger", nx, ny, model.mynn_width][4])


def single_tables(run) -> int:
    """The copies in single precision the run's Thompson scheme keeps (gpuwm.core.thompson_f32), one set for a card.

    The units of WRF 3.9 and of the hail-aware scheme stay in double precision and make none.
    """
    if run.mp_physics not in (8, 28) or run.thompson_version == "wrf_39_noaa":
        return 0
    return THOMPSON_SINGLE_TABLES if run.mp_physics == 8 else AEROSOL_SINGLE_TABLES


def _block_beside_radiation(model, run, widest) -> int:
    """What of the physics block stays on the card beside the radiation call.

    THE BREAKAGE: the call and the block were charged as one after the other for every suite whose blocks were not all
    read. Only the older RRTMG works in the block (gpuwm.core.transient_block.radiation_borrows). RTE has its arrays
    beside it, and mp 28, mp 10 and mp 8 with Grell-Freitas ran out of memory in their first radiation call.

    A domain kept in one piece is not charged: its price has room elsewhere, no such run was seen to end, and with the
    charge 449 x 369 x 49 with mp 18 and Grell-Freitas left a 16 GB card for windows.
    """
    if model.kept_whole and not run.aer_ra_feedback:
        return 0
    from gpuwm.core.transient_block import radiation_borrows_config
    from gpuwm.physics_compat import RRTMG_VARIANT_LEGACY, rrtmg_variant
    keeps = radiation_borrows_config(run, domains=1) or bool(model.gf_blocks)
    if not keeps or rrtmg_variant(run) != RRTMG_VARIANT_LEGACY:
        return widest if keeps else 0
    return _block_the_call_cannot_use(model, run, widest)


def _block_the_call_cannot_use(model, run, widest) -> int:
    """What the older radiation leaves unused of the physics block above 107 levels, where the block has to stay.

    With mp 8 and mp 18 the step's own arrays are cut from the block and keep it on the card, so it cannot step aside
    for the call (gpuwm.core.transient_block.TransientBlock.step_aside). At its narrowest the call puts a part of its
    arrays there, all but the one that no longer fits whole.
    """
    from gpuwm.core import rrtmg_legacy as legacy
    if run.mp_physics not in (8, 18) or not legacy.deep_column(run.nz):
        return 0
    columns = min(int(run.nx) * int(run.ny), int(legacy._lw.BATCH_CHUNK_QUANTUM))
    layers = legacy._prep.compute_lw_nlayers(int(run.nz) + 1, model.experiment.vertical.p_top)
    in_block = legacy.legacy_borrowed_take_bytes(
        ncol=columns, nz=int(run.nz), p_top=model.experiment.vertical.p_top,
        resident_threads=model.profile.resident_thread_capacity)
    return max(0, widest - in_block + 4 * columns * layers * legacy._lw.NGPTLW)


def radiation_peak(model, run) -> int:
    """The radiation call of one buffer at its highest."""
    from gpuwm.config import radiation_scheme_ids
    from gpuwm.core.child_memory import _radiation
    from gpuwm.core.rrtmgp import paired_radiation
    from gpuwm.physics_compat import RRTMG_VARIANT_LEGACY, rrtmg_variant
    if run.aer_ra_feedback:
        # The ordinary solver in the narrowest pieces, and the domain's columns on their way in. What the plan gives it
        # beyond that is a term of its own (preflight.fit_aerosol_radiation).
        from gpuwm.core.chem_radiation import piece_bytes
        from gpuwm.core.rrtmgp import DEFAULT_COLUMN_CHUNK
        return (piece_bytes(run, model.experiment.vertical.p_top, DEFAULT_COLUMN_CHUNK)
                + 4 * int(run.nx) * int(run.ny) * (27 * (int(run.nz) + 1) + 38))
    if (4 in radiation_scheme_ids(run) and rrtmg_variant(run) != RRTMG_VARIANT_LEGACY
            and paired_radiation(run.nz, model.experiment.vertical.p_top)):
        return int(_radiation(run, model.experiment.vertical.p_top, allow_loan=False))
    deep = _deep_radiation(model, run)
    if deep is None and 7 not in radiation_scheme_ids(run):
        # The older RRTMG above 107 levels takes as much of a wave as the card can give, and at least this
        # (rrtmg_legacy.legacy_narrow_chunk_width).  Charged a whole wave, 4.0 GB at 200 levels, a domain of
        # 200 x 160 x 200 had no tiling at all below 8.02 GiB.
        deep = model.least_radiation_call_bytes(run.nx * run.ny)
    return int(deep or model.radiation_storage_bytes(run.nx * run.ny))


def _deep_radiation(model, run) -> int | None:
    """The call of a column too deep for the paired kernels, where the run cuts its pieces to the card by itself.

    ``None`` where the ordinary solver's width is somebody's choice, and where no spectrum leaves the paired kernels.

    THE BREAKAGE: such a call was charged both spectra of 3,125 columns at once, 7.3 GiB at 200 levels, which no run
    has to take: a piece is half of what the card can give, down to 64 columns (rrtmgp._fitting_ordinary_chunk). A
    domain of 200 x 160 x 200 had no tiling at all below 8.3 GiB, and 14.9 GiB was the plan for windows that held 9.2.
    """
    import os

    from gpuwm.config import radiation_scheme_ids
    from gpuwm.core import rrtmgp, rrtmg_fast
    from gpuwm.core.child_memory import _radiation
    from gpuwm.physics_compat import RRTMG_VARIANT_LEGACY, rrtmg_variant
    if (tuple(radiation_scheme_ids(run)) != (4, 4) or rrtmg_variant(run) == RRTMG_VARIANT_LEGACY
            or not rrtmg_fast.enabled(rrtmgp=True) or os.environ.get("GPUWM_RRTMGP_COLUMN_CHUNK", "").strip()
            or int(model.experiment.column_chunk) != rrtmgp.DEFAULT_COLUMN_CHUNK):
        return None
    top = model.experiment.vertical.p_top
    layers = [int(run.nz) + extra for extra in rrtmgp.rrtmgp_above_model_layer_counts(top)]
    deep = [rrtmgp.ordinary_piece_bytes_per_column(count, rrtmgp.gas_table_shape(name).ngpt)
            for name, count in zip(("lw", "sw"), layers) if not rrtmgp.paired_solver_fits(count)]
    if not deep:
        return None
    columns = int(run.nx) * int(run.ny)
    # The window's own columns on their way in: profiles, paths, radii and masks, and the surface planes.
    window = 4 * columns * (27 * (int(run.nz) + 1) + 38)
    piece = math.ceil(min(columns, DEEP_RADIATION_COLUMNS) * max(deep) / rrtmgp.ORDINARY_FREE_SHARE)
    paired = int(_radiation(run, top, allow_loan=False)) if len(deep) < len(layers) else 0
    return max(window + piece, paired)


def adjusted(model, nx, ny, terms) -> dict:
    """``terms`` of one buffer of ``nx x ny``, corrected from its own ledger, each correction a named row."""
    from gpuwm.core import arwen_plus
    prices, key = model._cache, ("ledger", nx, ny, model.mynn_width)
    if key not in prices:
        prices[key] = _from_ledger(model, itemize(model, nx, ny), nx, ny)
    resident, replaced, gone, transient, widest, radiation = prices[key]
    if model.gf_blocks:         # Grell-Freitas in the block, as many blocks a processor as the plan gave it
        from gpuwm.core.gfl_lanes import block_bytes
        with arwen_plus.priced_for(model.experiment):
            widest = max(widest, block_bytes(model.cfg.nz, nx * ny, model.profile.multiprocessor_count, model.gf_blocks))
    # One phase of the step at a time: the radiation call beside what stays of the block, or the block's tenants beside
    # the step's own arrays. Where every live block was read, the step's own arrays are counted beside the call too.
    step = transient + widest
    return {**terms, "resident_bytes": resident, "step_transient_bytes": step,
            "radiation_named_storage_bytes": radiation if listed(model) else max(
                0, radiation + _block_beside_radiation(model, model.piece(nx, ny), widest) - step),
            "block_adjustment_bytes": -replaced, "absent_adjustment_bytes": -gone}


def _from_ledger(model, domain, nx, ny) -> tuple:
    """What ``domain``, the ledger of one buffer (:func:`itemize`), says whatever room Grell-Freitas has: the bytes that
    stay, those the block replaces, those no fast step has, the step's own, the block's widest tenant, the radiation."""
    from gpuwm.core import arwen_plus
    from gpuwm.core.thompson_tile_price import _views
    run = model.piece(nx, ny)
    items = {i.name: i for i in domain.items}
    size = lambda names: sum(items[n].nbytes for n in names if n in items)
    with arwen_plus.priced_for(model.experiment):          # the fused walk asks for a quarter less, and the run walks so
        replaced, widest = _block(run, items)
    columns = sum(i.nbytes for i in domain.items if i.category == "transient" and i.name.startswith("columns/"))
    transient, radiation = domain.transient_bytes - columns, radiation_peak(model, run)
    if run.aer_ra_feedback:
        from gpuwm.core.chem_radiation import PIECE_ROWS
        transient -= size(PIECE_ROWS)
    if listed(model):
        absent = {*_BARE_STEP, *_PACKED_SCALARS, *_IN_REGISTERS, *_IN_REGISTERS_OF[run.mp_physics]}
        gone = sum(i.nbytes for i in domain.items
                   if i.category != "transient" and (i.name in absent or i.name.startswith(_IN_REGISTERS_EACH)))
        return domain.resident_bytes, replaced, gone, transient, widest, radiation
    gone = size(_BARE_STEP)
    if "arwen_plus_scalar_frame" in items:
        gone += size(_PACKED_SCALARS)
    if run.mp_physics in (8, 18):
        gone += _views(items)
    # The land scheme's own graph is never taken inside a window's step graph.
    gone += size(("noahmp_lsm/cuda_graph_pool",))
    return domain.resident_bytes + SMALL_BYTES, replaced, gone, transient, widest, radiation


def layout(model, nx, ny) -> tuple[int, int]:
    """How many windows of ``nx x ny`` stand along each axis."""
    run, halo = model.cfg, model.halo
    return tuple(1 if window >= whole else max(1, math.ceil((whole - 2 * halo) / max(1, window - 2 * halo)))
                 for whole, window in ((int(run.nx), nx), (int(run.ny), ny)))


def forcing_bank(model, nx, ny) -> int:
    """What the edge data hold on the card beside each buffer's own slot (gpuwm.core.edge_store)."""
    from gpuwm.core import edge_store
    ax, ay = layout(model, nx, ny)
    if ax * ay == 1:
        return 0
    return edge_store.card_bytes(model.edge_way, model.cfg, nx, ny, edge_store.sides_of(ax, ay))


def neighbour_strips(model, nx, ny, nbuffers, *, sized=True) -> int:
    """The rows between windows that two buffers keep on the card in their old state (tilestream.rings), one step long."""
    if nbuffers < 2:
        return 0
    from tilestream import autoplan
    run = model.cfg
    # Without a shape, the least any layout keeps: the search for the largest window needs a price that grows with the
    # window, and the layout it finds is priced at its own shape.
    rows = (layout(model, nx, ny)[1] - 1 if sized else 1) * model.halo
    if "store_bytes" not in model._cache:
        model._cache["store_bytes"] = autoplan.footprint_for(run).store_bytes(int(run.nx) * int(run.ny) * int(run.nz))
    return math.ceil(model._cache["store_bytes"] * min(1., rows / int(run.ny)))


def shared_terms(model, nx, ny, *, nbuffers=1, sized=True) -> dict:
    """What the run holds once beside its buffers; ``sized=False`` for a bound over every window of that many cells."""
    key = "shared", nx, ny, nbuffers, sized, model.edge_way, model.offline_tiles, model.forcing_edges
    if key not in model._cache:
        model._cache[key] = _shared_terms(model, nx, ny, nbuffers, sized)
    return model._cache[key]


def _shared_terms(model, nx, ny, nbuffers, sized) -> dict:
    from gpuwm.config import radiation_scheme_ids
    from gpuwm.core import edge_store
    from gpuwm.core.child_memory import child_side_words
    from gpuwm.core.preflight import k_distribution_bytes
    from gpuwm.physics_compat import RRTMG_VARIANT_LEGACY, rrtmg_variant
    run = model.cfg
    if not nx or not ny:
        return {}
    bands = {} if model.kept_whole else {"window_bands_bytes": model.window_bands_bytes(nx, ny, sized=sized)}
    bands = {name: size for name, size in bands.items() if size}
    if listed(model):
        bank = (model.forcing_bank_bytes(nx, ny, nbuffers) if model.nest_route else
                forcing_bank(model, nx, ny) if sized or model.edge_way == "sent" else
                edge_store.card_bytes(edge_store.DOMAIN, run, nx, ny, None))
        return {"forcing_bank_bytes": bank,
                "neighbour_strips_bytes": neighbour_strips(model, nx, ny, nbuffers, sized=sized),
                "pbl_tendency_bytes": 8 * 4 * nx * ny * run.nz, "second_k_tables_bytes": k_distribution_bytes(),
                "single_tables_bytes": THOMPSON_SINGLE_TABLES if run.mp_physics == 8 else 0,
                "packing_bytes": PACKING_BYTES, **bands}
    whole = 4 * 2 * sum(child_side_words(run))
    # A price that knows no window counts the one copy for the domain.
    bank = forcing_bank(model, nx, ny) if sized else 0 if model.edge_way == "sent" else whole
    # No run holds a second copy at its peak: this row covers the small blocks that have none of their own.
    terms = {"forcing_bank_bytes": bank, "packed_forcing_bytes": whole, **bands}
    if single_tables(run) and not model.kept_whole:
        terms["single_tables_bytes"] = single_tables(run)
    if run.bl_pbl_physics == 5:
        terms["pbl_tendency_bytes"] = 8 * 4 * nx * ny * run.nz
    if (4 in radiation_scheme_ids(run) and rrtmg_variant(run) != RRTMG_VARIANT_LEGACY
            and not (model.paired_thompson or model.paired_moist)):
        terms["second_k_tables_bytes"] = k_distribution_bytes()
    return terms


def loader_bytes(model, pool, fixed) -> int:
    """The price :func:`vram_bytes` puts under every window for a loader whose pool is ``pool``, with two buffers.

    The loader's slab is sized with it: by another share the smallest window of 2000 x 1600 x 49 cost 8.53 GiB of 8.52.
    """
    return int(held_bytes(model, pool, 2) + fixed["cuda_context_bytes"] + fixed["local_memory_bytes"]
               + sum(card_terms(model, fixed["local_memory_bytes"]).values()))


def card_terms(model, local_memory_bytes=None) -> dict:
    """What the process holds outside the pool beside the context and the kernels' stack."""
    cfg, terms = model.cfg, {"fixed/kernel_code_bytes": CODE_BYTES}
    if 3 in (cfg.cu_physics, cfg.shcu_physics) and getattr(cfg, "cu_gf_version", "wrf_461") == "gfl_873b414":
        from gpuwm.core.gfl_lanes import SPILL_HEAP_BYTES, stack_bytes
        if local_memory_bytes is None:
            local_memory_bytes = model.fixed_terms()["local_memory_bytes"]
        stack = model.profile.reservation_bytes(stack_bytes(model.profile)) - local_memory_bytes
        terms.update({"fixed/kernel_code_bytes": 2 * CODE_BYTES, "fixed/cumulus_heap_bytes": SPILL_HEAP_BYTES,
                      "fixed/cumulus_stack_bytes": max(0, stack)})
    elif cfg.cu_physics or cfg.shcu_physics:
        # Grell 3D on 434 x 348 x 49 in two windows, planned at 10,239 of 10,240 MiB with half as much again, held 10,298
        # on an RTX 5070 Ti.
        terms["fixed/kernel_code_bytes"] = CODE_BYTES * (4 if cfg.cu_physics == 5 else 3) // 2
    return terms


def held_bytes(model, used, nbuffers=1) -> int:
    """What the pool holds when it has given out ``used`` bytes to ``nbuffers`` buffers and the run."""
    if listed(model):
        return int(used) + math.ceil(LISTED_SPARE_SHARE * int(used))
    if nbuffers == 1 and model.cfg.bl_pbl_physics == 5 and not model.kept_whole:
        # One buffer steps one window after the other: the next one takes the blocks the last one gave back. A whole
        # domain with Grell-Freitas held 5 % more than this share gives.
        return int(used) + math.ceil(ONE_BUFFER_SPARE_SHARE * int(used))
    return int(used) + min(math.ceil(POOL_SPARE_SHARE * int(used)), POOL_SPARE_BYTES)


def nest_pool_bytes(model, buffers, nx, ny, nbuffers, *, sized=True) -> int:
    """The pool of a nest in windows: what the run holds once beside ``buffers`` bytes of buffers, and what it keeps."""
    fixed = model.fixed_terms()
    return held_bytes(model, int(buffers) + fixed["k_tables_bytes"] + fixed["physics_tables_bytes"]
                      + fixed["template_resident_bytes"]
                      + sum(shared_terms(model, nx, ny, nbuffers=nbuffers, sized=sized).values()))


def vram_bytes(model, buffers, nx, ny, *, nbuffers=1, sized=True) -> int:
    """The whole price of ``buffers`` bytes of windows of ``nx x ny``; the run's own part alone at zero."""
    fixed = model.fixed_terms()
    tables = fixed["k_tables_bytes"] + fixed["physics_tables_bytes"]
    pool = int(buffers) + tables + fixed["template_resident_bytes"] + sum(
        shared_terms(model, nx, ny, nbuffers=nbuffers, sized=sized).values())
    pool = max(pool, fixed["loader_pool_peak_bytes"] + tables) if buffers else pool
    return int(held_bytes(model, pool, nbuffers) + fixed["cuda_context_bytes"] + fixed["local_memory_bytes"]
               + sum(card_terms(model).values()))


def whole_estimate(exp, estimate, *, width=None):
    """``estimate`` for an ordinary fast root kept whole, priced from the ledger its windows have; else as it stands.

    A whole domain is one window without a halo: the same steps, the same blocks. The general envelope counts every
    slot beside the others, and called for tiles where the domain fits: the 3 km HRRR suite at 480 x 416 x 49 was
    priced at 15,419 MiB on an RTX 5070 Ti and holds 11,534 (tests/test_whole_root_price.py has the readings).

    A slab of a split run (``[devices]``) is such a window too: the caller hands in the slab as a domain of its own and
    the ``width`` its boundary layer walks (gpuwm.core.devices_memory.estimate_devices, tests/test_split_block_price.py).
    """
    from gpuwm.experiment import ExperimentConfig
    if (not isinstance(exp, ExperimentConfig) or exp.projection is None or len(exp.domains) != 1
            or exp.root.grid_id != 1 or exp.nudging is not None or getattr(exp.relocation, "enabled", False)
            or getattr(exp.devices, "enabled", False) or type(estimate).__name__ != "ExperimentMemoryEstimate"
            or estimate.local_memory_profile is None or estimate.envelope_family != "linux" or estimate.hydro_memory):
        return estimate
    from gpuwm.core import streaming
    from gpuwm.core.prepared_tile_memory import PreparedTileMemory
    options = streaming.StreamingOptions(mode="on")
    model = PreparedTileMemory(replace(exp, tiles=options), estimate.local_memory_profile,
                               estimate.retained_forcing_intervals, options=options, kept_whole=True)
    if not model.root_route or not _measured_suite(_beside_chemistry(exp.root.run)):
        return estimate
    run = exp.root.run
    if run.bl_pbl_physics == 5:
        from gpuwm.core.mynn_pbl_scratch import resolve_mynn_column_chunk
        model = model.with_mynn_width(resolve_mynn_column_chunk(run.nz) if width is None else width)
    terms = model.terms(run.nx * run.ny * run.nz, 1, (run.nx, run.ny))
    pool = terms["pool_with_headroom_bytes"]
    priced = _whole_class()(**{**vars(estimate), "whole_pool_bytes": pool, "whole_given_out_bytes": terms["pool_bytes"],
                               "whole_outside_bytes": terms["vram_bytes"] - pool})
    return priced if priced.peak_envelope_bytes < estimate.peak_envelope_bytes else estimate


def _beside_chemistry(run):
    """``run`` without its chemistry where a whole domain with it was read block by block, else ``run``.

    THE BREAKAGE: the chemistry left such a domain to the general envelope, which counts the slots that borrow the
    boundary layer's block a second time (1,684 MiB with 450 x 369 x 49) and a margin on every row. Above 80 levels,
    where the other suites are priced phase by phase, it refused 200 x 160 x 128 on 9.0 GiB as needing 10.5.
    """
    from gpuwm.physics_compat import RRTMG_VARIANT_LEGACY, rrtmg_variant
    if run.chem_sets not in _CHEMISTRY_READ or not run.aer_ra_feedback or rrtmg_variant(run) == RRTMG_VARIANT_LEGACY:
        return run
    if run.nz > _CHEMISTRY_READ_LEVELS:
        return run
    return replace(run, chem_sets="", aer_ra_feedback=0, nz=min(run.nz, _SUITE_LEVELS))


#: Sets of the chemistry whose rows were found in the list of live blocks.
_CHEMISTRY_READ = ("gocart_primary",)
#: The deepest column of such a domain whose blocks were read, and that of the suites without chemistry.
_CHEMISTRY_READ_LEVELS, _SUITE_LEVELS = 160, 80


def _measured_suite(run) -> bool:
    """The suites with a reading: what :data:`tests/test_root_tile_price.py` and the whole readings cover."""
    from gpuwm.config import radiation_scheme_ids
    return (run.mp_physics in (8, 18, 28) and run.bl_pbl_physics in (1, 2, 5) and run.sf_surface_physics in (2, 3, 4)
            and run.cu_physics in (0, 3) and not run.shcu_physics and radiation_scheme_ids(run) == (4, 4)
            and run.nz <= _SUITE_LEVELS and not run.sf_urban_physics and not run.chem_sets and not run.dfi_opt and not run.ifire)


def _listed_suite(run) -> bool:
    """The suites with a list of every live block: Thompson and NSSL with either MYNN, RUC and the RTE radiation."""
    from gpuwm.physics_compat import RRTMG_VARIANT_LEGACY, rrtmg_variant
    return (_measured_suite(run) and run.mp_physics in (8, 18) and run.bl_pbl_physics == 5
            and run.bl_mynn_version in ("wrf_461", "gsd_41") and run.sf_surface_physics == 3 and not run.cu_physics and rrtmg_variant(run) != RRTMG_VARIANT_LEGACY)


def _whole_class():
    """The estimate's class, made where it is first asked for: the module of the general one imports this one."""
    global _WHOLE
    if _WHOLE is None:
        from dataclasses import dataclass
        from gpuwm.core.preflight import ExperimentMemoryEstimate

        @dataclass(frozen=True, kw_only=True)
        class WholeRootEstimate(ExperimentMemoryEstimate):
            whole_pool_bytes: int = 0
            #: The part of the pool the run has in use at its highest; the pool can give the rest back.
            whole_given_out_bytes: int = 0
            whole_outside_bytes: int = 0

            @property
            def alloc_estimate_bytes(self):
                return self.whole_pool_bytes + self.history_snapshot_bytes + self.wider_radiation_bytes

            @property
            def peak_envelope_bytes(self):
                return self.alloc_estimate_bytes + self.whole_outside_bytes

            @property
            def envelope_basis(self):
                return ("Fast main domain. Each block of the card counted once, as the forecast lays them out, with "
                        "the room the pool keeps beside them, CUDA context, kernels and their stack.")

            def peak_envelope_terms(self):
                wider = (f"wider pieces of the aerosols' radiation {self.wider_radiation_bytes} + "
                         if self.wider_radiation_bytes else "")
                return (f"pool {self.whole_pool_bytes} + frame on the card {self.history_snapshot_bytes} + {wider}outside "
                        f"the pool {self.whole_outside_bytes} = {self.peak_envelope_bytes} bytes")

        _WHOLE = WholeRootEstimate
    return _WHOLE


_WHOLE = None
