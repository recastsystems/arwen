"""Device accounting specific to generic single-domain offline children.

The forecast and the geometry search ask this same estimator.  Do not
apply these corrections to the physical workspace estimates: they already
price launch depth and overlapping lifetimes.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import fields, replace


def price_checked(platform, term):
    """Require separate evidence before narrowing the ordinary inventory.

    The legacy column price has its own selected-entry readings. Other
    measured shortcuts also require the relevant production module rows.
    A pair can have several partial recordings, none complete by itself.
    """
    from gpuwm.core.storm_platform import checked

    if not checked(platform, term):
        return False
    if term in ("legacy_shin", "child_views"):
        return True
    from gpuwm.core.kernel_frame_recordings import KERNEL_LOCAL_FRAME_RECORDINGS

    needed = {"nssl2", "nssl2_driver_support", "rrtmgp_rte"}
    for record in KERNEL_LOCAL_FRAME_RECORDINGS:
        if record.platform_key == platform and record.platform_family == "linux":
            needed.difference_update(record.frames)
            if not needed:
                return True
    return False


def card_not_asked(profile):
    """Whether this price is for a card nobody has read.

    Identity, not equality: a real card can carry the same census, and a
    compiler that could not be read is not the same as no reading.
    """
    from gpuwm.core.device_inventory import ABSENT_CARD_PROFILES

    return profile is None or any(profile is absent for absent in ABSENT_CARD_PROFILES)


def shallow_nssl_checked(profile, term="nssl_64"):
    """Whether the stack of NSSL through 64 levels was read for this compiler.

    The reference profiles stand for a card nobody has asked yet: there is
    no compiler to judge, and the run prices the child again on the real
    card before it starts. A compiler that is not listed, or could not be
    read, is charged :data:`UNREAD_NSSL_FRAME`.
    """
    return card_not_asked(profile) or price_checked(profile.compile_platform, term)


def paired_radiation_stack(profile, nz):
    """The stack of the paired radiation solvers of a fast nest; ``None`` keeps the row of the full column (HIP).

    The recorded 3,600 bytes are for 128 layers. The kernel is built for the
    column it is given: shortwave takes 28 bytes a layer and 24, read at 50,
    62, 65, 77, 81, 93, 101 and 128 layers. Longwave takes 17 bytes a layer
    and has the layers above the model top too, so a shallow column is
    charged as one of 49 levels. Every compiler read gives the same bytes; one
    nobody has read is charged an eighth more.
    """
    if not _cuda(profile):
        return None
    read = 28 * (max(int(nz), 49) + 1) + 24
    known = card_not_asked(profile) or price_checked(profile.compile_platform, "rte_levels")
    return read if known else read + read // 8


def _cuda(profile):
    return getattr(profile, "backend", "cuda") == "cuda"


#: Bytes a thread of NSSL's fallout through 64 levels, the first step included, and of the entries for 256 levels, which
#: nssl2_driver_support launches above 64 levels only.
SHALLOW_NSSL_FRAME, DEEP_NSSL_FRAME = 112, 15_504
SHALLOW_NSSL_LEVELS = 64
#: The same for a compiler nobody has read. No entry a step starts through 64 levels keeps a column on the stack: they
#: need at most 280 bytes on RTX 40 and RTX 50 with every compiler read, and at most 216 as built for RTX 20 to RTX 50.
UNREAD_NSSL_FRAME = 512


def launched_nssl(frames, runs, profile, term="nssl_64"):
    """``frames`` with NSSL at the entries these domains launch, for a nest and for a main domain alike."""
    storms = [run for run in runs if run.mp_physics == 18]
    if not storms or not _cuda(profile):
        return frames
    from gpuwm.core import nssl2_fast
    from gpuwm.core.nssl2_shape import DEFAULT_SHAPES, resolved_shapes
    if any(run.nz > SHALLOW_NSSL_LEVELS and not (
            nssl2_fast.falls_in_registers(int(run.nz), profile) and resolved_shapes(
                run.nssl_alphah, run.nssl_alphahl, run.nssl_icdx, run.nssl_icdxhl) == DEFAULT_SHAPES) for run in storms):
        return frames
    units = ("nssl2", "nssl2_driver_support")
    if any(frames.get(unit, 0) > DEEP_NSSL_FRAME for unit in units):
        return frames       # A larger reading than the one the pair was read with: it counts.
    frame = SHALLOW_NSSL_FRAME if shallow_nssl_checked(profile, term) else UNREAD_NSSL_FRAME
    return dict(frames, **dict.fromkeys(units, frame))


def _fast_child(cfg):
    from gpuwm.core import regional_speed as speed

    return (cfg.specified and not cfg.nested and cfg.moist
            and cfg.bl_pbl_physics in (1, 5, 11)
            and cfg.sf_surface_physics in (2, 3, 4)
            and not (cfg.cu_physics or cfg.shcu_physics or cfg.chem_sets
                     or cfg.dfi_opt or cfg.ifire or cfg.sf_urban_physics)
            and speed.fast_defaults_active() and speed._mode_now() == "fast"
            and not speed.wrf_exact_requested() and not speed._adjoint_attached())


def _ordinary_cuda_child(cfg, estimate):
    return (estimate.envelope_family == "linux"
            and estimate.local_memory_profile is not None
            and estimate.local_memory_profile.backend == "cuda"
            and not estimate.hydro_memory and len(estimate.domains) == 1
            and not estimate.uses_shared_scratch_arena
            and not estimate.uses_shared_dycore_state_workspace
            and _fast_child(cfg))


def _default_nssl(cfg, estimate):
    from gpuwm.core import nssl2_contract, nssl2_shape, transient_block

    return (cfg.mp_physics == 18 and cfg.nssl_cccn == 0.5e9
            and nssl2_contract.resolve_nssl2_mode_for_config(cfg) == nssl2_contract.DEFAULT_MODE
            and nssl2_shape.resolved_shapes(cfg.nssl_alphah, cfg.nssl_alphahl,
                                          cfg.nssl_icdx, cfg.nssl_icdxhl)
            == nssl2_shape.DEFAULT_SHAPES
            and (not estimate.uses_legacy_radiation
                 or transient_block.radiation_borrows_config(cfg, domains=1)))


def _concentration_views(cfg, estimate):
    """Remove only physical aliases of the already allocated NSSL tensor.

    PhysicsDriver builds the production binding before the first PBL
    call or scalar diffusion. Each 3-D view lives in one of its sixteen
    rows. MYNN finishes coupling before diffusion, and the NSSL gather
    overwrites the rows only after RK. Keep the tensor and all callers'
    state fields. Do not credit optional first-step rebindings here.
    """
    from gpuwm.core import step_scratch as step

    domain = estimate.domains[0]
    volume = (cfg.nz, cfg.ny, cfg.nx)
    owners = [i for i in domain.items if i.name == "nssl2_driver_state"]
    if (len(owners) != 1 or owners[0].category != "scratch"
            or owners[0].shape != (len(step._NSSL_TENDENCIES), *volume)
            or owners[0].dtype != "float32" or owners[0].itemsize != 4):
        return estimate
    views = set(step._NSSL_TENDENCIES)
    if cfg.bl_pbl_physics == 5 and cfg.bl_mynn_version in ("gsd_41", "wrf_461"):
        views.update(step._NSSL_PBL)
    kept = tuple(i for i in domain.items
                 if not (i.name in views and i.category == "scratch"
                         and i.shape == volume and i.dtype == "float32" and i.itemsize == 4))
    if len(kept) == len(domain.items):
        return estimate
    return replace(estimate, domains=(replace(domain, items=kept),))


def _direct_history(cfg, estimate):
    """Count the resident field owners once when a child stages a frame.

    offline_child_run.emit_output waits for the previous write. Its device
    frame sends these exact arrays to ChildHistory, which downloads to host
    even on the blocking fallback. Keep the rest of the frame allowance
    including derived T/THM/P, broadcast base fields, reflectivity and all
    land and surface rows. No credit on a partially fitted snapshot.
    """
    if (not estimate.history_snapshot_bytes or cfg.mp_physics not in (8, 10, 18, 28, 50)
            or cfg.umove or cfg.vmove):
        return estimate
    from types import SimpleNamespace

    from gpuwm.io import history_layout as layout
    from gpuwm.io.history_selection import HistorySelection

    if estimate.history_snapshot_bytes != layout.history_frame_bytes(cfg):
        return estimate
    shapes = layout.produced_history_shapes(cfg)
    selected = set(HistorySelection().select(shapes))
    items = {item.name: item for item in estimate.domains[0].items
             if item.category == "state"}
    # Pass only prognostic volumes through the writer's own registry.
    # Do not discount a diagnostic that happens to have the same shape.
    moist = ("qi", "qs", "qg", "qh", "nr", "ni", "ns", "ng", "nwfa", "nifa",
             "qir", "qib", "qndrop", "qnr", "qni", "qns", "qng", "qnh",
             "qnn", "qvolg", "qvolh")
    state = SimpleNamespace(**{k: items[k] for k in moist if k in items})
    fields = layout.live_state_history_fields(state)
    for registry in (layout.CORE_DIRECT_STATE_FIELDS, layout.MOISTURE_STATE_FIELDS):
        fields.update({key: items[attr] for key, attr in registry.items() if attr in items})
    saved = sum(item.nbytes for key, item in fields.items()
                if key in selected and item.shape == shapes[key])
    if not saved:
        return estimate
    return replace(estimate, history_snapshot_bytes=estimate.history_snapshot_bytes - saved)


def _surface_lease(cfg, estimate):
    """RUC uses the MYNN block before the turbulence call, on the same stream."""
    if (cfg.mp_physics not in (8, 10, 18, 28, 50)
            or cfg.bl_pbl_physics != 5 or cfg.sf_sfclay_physics != 5
            or cfg.sf_surface_physics != 3 or cfg.num_soil_layers not in (6, 9)
            or cfg.bl_mynn_version not in ("wrf_461", "gsd_41")
            or cfg.sf_surface_mosaic or cfg.spp_lsm):
        return estimate
    from gpuwm.core import mynn_pbl_scratch as mynn, regional_speed, ruc_memory
    from gpuwm.core.transient_block import GROW_QUANTUM

    if not regional_speed.fast_libm_enabled("fast"):
        return estimate
    items = {item.name: item for item in estimate.domains[0].items}
    zero = items.get(mynn.SLOT_ZERO_FACE)
    work = items.get("ruc/sfctmp_workspace")
    outputs = items.get("ruc/sfctmp_outputs")
    if zero is None or work is None or outputs is None:
        return estimate
    # Read the width selected in the original plan, without another
    # availability probe or a second resolution of an environment override.
    width, rem = divmod(zero.shape[0], cfg.nz + 1)
    if rem or not width:
        return estimate
    _, turbulent = mynn.mynn_pbl_borrowed_bytes(
        width, cfg.nz, bl_mynn_version=cfg.bl_mynn_version)
    n = cfg.nx * cfg.ny
    _, words = ruc_memory.sfctmp_scratch_layout(n, cfg.num_soil_layers)
    slab = (words * 4 + 511) // 512 * 512
    expected = ruc_memory.allocation_bytes(
        ruc_memory.sfctmp_output_allocations(n, cfg.num_soil_layers))
    if work.nbytes < slab or outputs.nbytes != expected:
        return estimate
    # ruc_gpu.surface_workspace leases exactly the slab and outputs.
    # The driver, pointers, masks, tables and flags remain private. Only
    # claim the smaller lease, retaining a full block growth quantum and
    # taking no extra credit for a wider legacy radiation lease.
    credit = min(turbulent, slab + expected) - GROW_QUANTUM
    if credit <= 0:
        return estimate
    return replace(estimate, transient_block_credit_bytes=(
        estimate.transient_block_credit_bytes + credit))


def _paired_config(cfg):
    from gpuwm.config import radiation_scheme_ids

    # Stay within the audited paired-radiation cases. Legacy RRTMG can
    # spend spare memory on a wider batch which needs a separate bound.
    return (cfg.mp_physics in (8, 10, 18, 28, 50) and cfg.sf_sfclay_physics in (1, 5)
            and cfg.ra_rrtmg_variant == "rte-rrtmgp" and radiation_scheme_ids(cfg) == (4, 4))


def _audited(estimate):
    return price_checked(getattr(estimate.local_memory_profile, "compile_platform", None), "child_views")


def live_platform(cfg):
    """Resolve a generic child profile only at the live card reader."""
    from gpuwm.core import preflight

    if (preflight.envelope_platform() == "linux" and cfg.mp_physics in (8, 10, 28, 50)
            and _fast_child(cfg) and _paired_config(cfg)):
        platform = preflight.read_compile_platform()
        if price_checked(platform, "child_views"):
            return platform
    return None


def _ysu_views(cfg, estimate):
    """Match the persistent out= buffers supplied by PhysicsDriver._run_ysu."""
    from gpuwm.core import regional_speed
    from gpuwm.core.physics_inventory import physics_retains_ysu_output

    if (cfg.bl_pbl_physics != 1 or physics_retains_ysu_output(cfg)
            or not regional_speed.ysu_reuse_enabled("fast")):
        return estimate
    domain = estimate.domains[0]
    persistent = {i.name: i for i in domain.items if i.category == "scratch"}

    def reused(item):
        if item.category != "transient" or not item.name.startswith("ysu_output/"):
            return False
        name = item.name.removeprefix("ysu_output/")
        owner = persistent.get("ysu_out_" + name)
        # kpbl and cloudflg are int32 views of four-byte scratch.
        return (owner is not None and item.shape == owner.shape
                and item.itemsize == owner.itemsize == 4)

    items = tuple(i for i in domain.items if not reused(i))
    if len(items) == len(domain.items):
        return estimate
    return replace(estimate, domains=(replace(domain, items=items),))


def _forecast_fluxes(estimate):
    """The advection-only test helper is unreachable with active physics."""
    # dycore.step rejects physics with acoustic=False. Only that branch
    # calls advection.add_advection_tendencies. Keep both the RK fluxes
    # and their means, and every prognostic and held tendency.
    domain = estimate.domains[0]
    dry = {"adv_ru", "adv_rv", "adv_rw"}
    items = tuple(i for i in domain.items if i.category != "scratch" or i.name not in dry)
    if len(items) == len(domain.items):
        return estimate
    return replace(estimate, domains=(replace(domain, items=items),))


def _thompson_views(exp, cfg, estimate):
    """Use the established MP8 ownership ledger, without assuming a block size."""
    if cfg.mp_physics != 8 or cfg.bldt != 0:
        return estimate
    from gpuwm.core import child_memory, step_scratch

    if not child_memory._supported(exp, estimate, estimate.local_memory_profile):
        return estimate
    domain = estimate.domains[0]
    items = {i.name: i for i in domain.items}
    if len(items) != len(domain.items):
        return estimate
    # Coupling has consumed the MYNN rates before mixing. Transport
    # follows the acoustic loop, then MP consumes the post-RK state.
    # A zero block allowance excludes optional after-physics offsets.
    pitch = child_memory._up(4 * (cfg.nz + 1) * cfg.ny * cfg.nx)
    loans, _ = child_memory._loans(cfg, items, 0, pitch)
    # Keep the two pressure work slots with order-sensitive owners, and
    # the graupel shadow populated by analysis before the first RK step.
    loans.difference_update(("pd_scale", "pd_divlow", "mp_thompson_graupel_number_shadow"))
    owners = {**step_scratch._SCALARS, **step_scratch._MICROPHYSICS, **step_scratch._MIXING}
    matched = {key for key in loans & owners.keys()
               if items[key].category == "scratch"
               and items[key].dtype == items[owners[key]].dtype == "float32"
               and items[key].itemsize == items[owners[key]].itemsize == 4}
    if not matched:
        return estimate
    kept = tuple(i for i in domain.items if i.name not in matched)
    return replace(estimate, domains=(replace(domain, items=kept),))


def price_general(exp, estimate):
    cfg = exp.domains[0].run
    if not _ordinary_cuda_child(cfg, estimate):
        return estimate
    revised = estimate
    if _default_nssl(cfg, estimate) and _audited(estimate):
        revised = _concentration_views(cfg, revised)
    revised = _direct_history(cfg, revised)
    revised = _surface_lease(cfg, revised)
    if _paired_config(cfg) and _audited(revised):
        revised = _forecast_fluxes(revised)
        revised = _ysu_views(cfg, revised)
        revised = _thompson_views(exp, cfg, revised)
    if revised is estimate or estimate.retained_forcing_intervals != 1:
        return revised

    # A parent supplies every transported species. When replacing the
    # generic root allowances, pay for the actual interval and any
    # outflow mirror, just as the child tile inventory does.
    from gpuwm.core.prepared_tile_memory import with_child_forcing
    return replace(revised, domains=(with_child_forcing(revised.domains[0], cfg),))


#: The models made inside one question about one domain, each with the switches it was made under, and what was read of
#: this computer.
_ONE_QUESTION: ContextVar[tuple[list, dict] | None] = ContextVar("tile_prices_of_one_question", default=None)


@contextmanager
def one_question():
    """Inside, equal models share what they priced.

    A size is asked for three times: whole or in windows, what the windows hold, and the run's own admission.  Each
    priced the same thousand windows anew, and ``gpuwm domain --tiles auto`` took minutes.
    """
    token = _ONE_QUESTION.set(([], {})) if _ONE_QUESTION.get() is None else None
    try:
        yield
    finally:
        if token is not None:
            _ONE_QUESTION.reset(token)


def asked_once(name, read):
    """``read()``, and the same answer for the rest of this question.

    Another program took main memory between the search for a size and the last check of it: ``gpuwm domain`` ended with
    a refusal of the size it had found, and not with a smaller one (29 Dec 2026).
    """
    question = _ONE_QUESTION.get()
    if question is None:
        return read()
    if name not in question[1]:
        question[1][name] = read()
    return question[1][name]


def with_known_prices(model):
    """``model``, with the prices an equal one took inside this question."""
    question = _ONE_QUESTION.get()
    if question is None:
        return model
    known = question[0]
    from gpuwm.core.arwen_plus import pricing_context
    from gpuwm.core.mynn_pbl_scratch import mynn_pricing_context
    here = mynn_pricing_context(), pricing_context()
    for other, at in reversed(known):
        if at != here:
            continue
        differs = [item.name for item in fields(model)
                   if item.name != "_cache" and getattr(other, item.name) != getattr(model, item.name)]
        if not differs:
            return replace(model, _cache=other._cache)
        if differs == ["loader_budget_bytes"] and not model._cache:
            # The loader's room sizes its slab.  What a window holds, kept under its size, does not know of it.
            model = replace(model, _cache={key: price for key, price in other._cache.items() if isinstance(key, tuple)})
    known.append((model, here))
    return model
