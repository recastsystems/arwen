"""Move driver-held physics continuation state across a nest relocation.

TWO INVENTORIES LIVE HERE, and they are separate because their fill
rules differ.  The per-column CONTINUATION slots below cold-start on
fresh ground.  The surface-radiation CARRIERS at the end of this module
cannot: a carrier is consumed on every surface step but produced only on
the radiation cadence, so fresh ground has to arrive already carrying a
flux, and it takes the same nearest-same-landmask-class donor fill the
land-surface continuation fields take.

WHY THIS EXISTS (user report, 2026-08-16, moving nests with Kain-
Fritsch: "really weird artifacts").  A discrete relocation carries the
restart layer's serialised STATE (:func:`gpuwm.core.nest_relocation.
relocatable_attrs`) and -- through the route preparers -- the land-
surface continuation fields.  Everything else the physics driver holds
per column was re-initialised from cold on the WHOLE child at every
accepted move: the KF NCA hold timers, the held cumulus rates,
PRATEC/RAINCV, the RAINC/RAINNC precipitation accumulators, the W0AVG
running trigger history.  Measured consequence on a moving KF nest:
convection cut off domain-wide at each move (held heating zeroed
mid-NCA), every column became simultaneously re-eligible (NCA back to
-100), the trigger memory restarted from zero (one 1/TST sample instead
of a converged mean), and the accumulated-precipitation products reset
to zero mid-run.  None of it is KF-only: RAINNC and UP_HELI_MAX reset
the same way.

THE RULE, so the inventory cannot rot: the shift set is DERIVED from
the restart registry, never hand-listed here.  What makes a slot
restart-serialised (``gpuwm.io.restart.SERIALIZED_SCRATCH_SLOTS``) is
exactly the property -- cross-step per-column memory that nothing
recomputes -- that makes it relocation-carried, and the cumulus
adapter's array inventory (``CUMULUS_CALLABLE_ARRAYS``) rides the same
contract. Raw PBL forcing uses DRIVER_HELD_FORCING_ATTRS from that same
registry: GF/New Tiedtke may consume it before the next PBL call after a
move. The overlap retains its rates and fresh ground starts at zero.
Positive-cadence PBL rates and radiation heating ride the same inventory.
After the transplant, PhysicsDriver.recouple_after_relocation applies the
ordinary mass coupling and face interpolation on the rebuilt grid to PBL,
radiation and cumulus rates. It runs no scheme and changes no cadence.

GEOMETRY.  The overlap shifts in index space with the same
:class:`~gpuwm.core.nest_relocation.RelocationPlan` window the
serialised-state transplant uses.  The freshly exposed strip takes each
slot's documented COLD value -- new ground has no convection memory --
which is 0 for every slot except ``cu_nca``, whose cold value is the
-100 eligibility sentinel (gpuwm/core/physics.py driver init;
module_cu_kfeta.F:3152-3156).

ACCUMULATED PRECIPITATION on new ground starts from the parent's totals
there (:func:`parent_strip_accumulations`), so every cell of the nest holds
the rain since the run began. That is WRF's rule and it does not depend on
feedback: RAINC, RAINSH and RAINNC are Registry ``rh01du``, SNOWNC,
GRAUPELNC, HAILNC and the ``prec_acc_dt`` totals ``rhdu``, and the ``d`` is
the interpolation ``med_interp_domain`` applies at every move
(share/mediation_nest_move.F) and at a nest's start inside the run
(share/mediation_integrate.F med_nest_initial); the physics start sets them
to zero only at the start of the simulation (module_physics_init.F).
The breakage this prevents: new ground started at zero, and with
``feedback = 1`` the next feedback put that zero over the parent's own
total, up to 38 mm at a cell of a wet case.
``nest_accumulation_archive = true`` keeps nest-only totals instead
(core.nest_accumulation): the outgoing interior in a fixed native frame,
zero on ground the nest was never on.
"""

from __future__ import annotations

import numpy as np

from gpuwm.core.physics_inventory import RADIATION_BOUNDARY_FLUXES

#: Cold-start value per registry slot for freshly exposed ground.  Every
#: slot not named here cold-starts at exactly 0.0 (the driver's own
#: zero-fill); ``cu_nca`` is the one non-zero initialisation the driver
#: performs (physics.py: ``self.cu_nca[...] = -100`` so every column is
#: eligible on the first call, WRF module_cu_kfeta.F:3152-3156).
PHYSICS_CONTINUATION_COLD_VALUES: dict[str, float] = {
    "cu_nca": -100.0,
}

#: A running minimum, and a maximum of a value that can lie below zero, starts
#: on new ground beyond any value, so the first step there sets it.  Named
#: breakage: ``output_diagnostics = 1`` started them at 0 on the ground a nest
#: moved onto, and T2MIN read 273 K at most (0 K in the operational HRRR's
#: package) until the window closed.
RUNNING_EXTREME_COLD_VALUES: dict[str, float] = {
    **{slot: 1.0e20 for slot in (
        "clwrf_t2clmin", "clwrf_q2clmin", "clwrf_skintempclmin",
        "t2min", "q2min", "skintempmin", "swradmin", "swnormmin")},
    # Kept in degrees Celsius until the window closes.
    "clwrf_t2clmax": -1.0e20, "clwrf_skintempclmax": -1.0e20,
}
PHYSICS_CONTINUATION_COLD_VALUES.update(RUNNING_EXTREME_COLD_VALUES)

#: What the restart registry holds that describes the GROUND, not the nest's
#: past: WRF's t_init, which ``diff_opt = 1`` takes off theta before it mixes
#: it.  A move rebuilds it for the new footprint, so nothing of the old one is
#: carried over it.  Named breakage: carried, it was 0 on the ground a nest
#: had just reached, so theta was mixed against a reference that jumped by the
#: whole base profile (over 100 K aloft) at the edge of the kept ground.
#: Lightning's latitude and longitude are the other two: at 0 N 0 E every flash
#: on that ground counted as cloud-to-ground.
FOOTPRINT_SLOTS = frozenset({"diff1_theta_initial", "ltng_lat", "ltng_lon"})

#: Whole-domain totals with more than one axis but none of the grid's: they go with the nest like its clocks.
DOMAIN_TOTAL_SLOTS = frozenset({"tke_budget_sums"})


def prime_coordinate_reference(state, cfg) -> None:
    """``diff_opt = 1``'s t_init for a moved nest, from its rebuilt base.

    The dycore forms it before a domain's first step and refuses to later;
    a moved nest's state is new while its clock has run.
    """
    if (int(getattr(cfg, "diff_opt", 2) or 0) != 1
            or getattr(state, "thb", None) is None):
        return
    from gpuwm.core.dycore import initialize_coordinate_reference

    initialize_coordinate_reference(state, cfg, evolved=False)


#: The key the cumulus adapter's trigger history travels under.  Not a
#: scratch slot -- it lives on the callable (restart serialises it as
#: ``cumulus/w0avg``) -- so it is namespaced the same way here.
W0AVG_KEY = "cumulus/w0avg"


def continuation_slots() -> tuple[str, ...]:
    """The relocation-carried scratch inventory: the restart registry.

    One list, owned by :mod:`gpuwm.io.restart`, answers both "what does
    a checkpoint carry" and "what does a relocation carry" for
    driver-held per-column continuation state -- the same single-list
    principle :func:`gpuwm.core.nest_relocation.relocatable_attrs`
    applies to the serialised state.
    """
    from gpuwm.io.restart import SERIALIZED_SCRATCH_SLOTS

    return tuple(sorted(SERIALIZED_SCRATCH_SLOTS))


def _host(value) -> np.ndarray:
    get = getattr(value, "get", None)
    if callable(get) and hasattr(value, "__cuda_array_interface__"):
        return np.ascontiguousarray(get())
    return np.ascontiguousarray(np.asarray(value))


def _array_module(value):
    if hasattr(value, "__cuda_array_interface__"):
        import cupy as cp

        return cp
    return np


def _to_card(value):
    """``value`` on the card, or as it is where there is no card (a test on the processor)."""
    try:
        import cupy as cp

        if cp.cuda.runtime.getDeviceCount() < 1:
            return value
    except Exception:  # noqa: BLE001 - no card
        return value
    return cp.asarray(np.ascontiguousarray(value))


def _capture(value, on_card=True):
    """Own the bytes across arena release without a device-to-host round trip.

    ``on_card=False`` keeps them in host memory instead, for a card that has no room for a second copy of the nest.
    """
    if not on_card:
        return np.array(_host(value), copy=True, order="C")
    xp = _array_module(value)
    return xp.array(value, copy=True, order="C")


def capture_continuation(state, driver, *, store=None) -> dict[str, np.ndarray]:
    """Copies of every registry slot on the outgoing child's device.

    Called while the outgoing child is whole (the runner's
    ``capture_outgoing`` seam -- host staging releases the device arrays
    right after).  Absent slots are simply not captured: a scheme that
    never allocated ``cu_*`` has no cumulus memory to move, and the
    restore side invents nothing.
    """
    def capture(name, value):
        # Shared PBL/GF rates occur in both manifests under the same key.
        if name in captured:
            return captured[name]
        if store is None:
            return _capture(value)
        # The template supplies inventory only. Copy canonical bytes directly;
        # copying its last slab first would allocate device buffers to discard.
        key = "scratch/" + name if "/" not in name else name
        if key not in store:
            raise ValueError(f"streamed continuation is missing canonical carrier {key}")
        return _host(store[key]).copy()

    captured: dict[str, np.ndarray] = {}
    existing = getattr(state, "existing_scratch", None)
    if callable(existing):
        for slot in continuation_slots():
            if slot in FOOTPRINT_SLOTS:
                continue
            value = existing(slot)
            if value is not None:
                captured[slot] = capture(slot, value)
    from gpuwm.io.restart import (CUMULUS_CALLABLE_ARRAYS,
                                  DRIVER_HELD_FORCING_ATTRS)

    for name in sorted(DRIVER_HELD_FORCING_ATTRS):
        value = getattr(driver, name, None)
        if value is not None:
            captured[f"held/{name}"] = capture(f"held/{name}", value)
    from gpuwm.io.restart import pbl_raw_manifest, pbl_diagnostic_manifest

    for key, value in {**pbl_raw_manifest(driver),
                       **pbl_diagnostic_manifest(driver)}.items():
        captured[key] = capture(key, value)
    # Radiation's physical heating rates already have canonical storage.
    # Carry them independently of surface fluxes: both feed future physics.
    for name in ("rthratenlw", "rthratensw"):
        value = getattr(driver, name, None)
        if value is not None:
            captured[f"driver/{name}"] = capture(f"driver/{name}", value)
    # ETARA accumulates cloud state between radiation calls. It belongs to
    # the ground column and must survive the same overlap transplant.
    from gpuwm.gfdleta_contract import GFDLETA_FIELDS
    for name in GFDLETA_FIELDS:
        value = getattr(driver, 'fields', {}).get(name)
        if value is not None:
            captured[f"fields/{name}"] = capture(f"fields/{name}", value)
    adapter = getattr(driver, "cumulus_callable", None)
    for name in sorted(CUMULUS_CALLABLE_ARRAYS):
        value = getattr(adapter, name, None)
        if value is not None:
            captured[f"cumulus/{name}"] = capture(f"cumulus/{name}", value)
    for name in ("nday", "nyear", "rainsh"):
        value = getattr(driver, "fields", {}).get(name)
        if value is not None:
            captured[f"fields/{name}"] = capture(f"fields/{name}", value)
    return captured


#: The rain totals since the run began.  New ground takes the parent's; under
#: ``nest_accumulation_archive`` these are the slots the archive holds.
STRIP_ACCUMULATORS = ("mp_rainnc", "mp_snownc", "mp_graupelnc", "mp_hailnc",
                      "cu_rainc", "mp_cloudnc")

#: What else belongs to the rain total and takes the parent's value on new
#: ground: the shallow scheme's RAINSH, which the driver holds, and the
#: totals of the running ``prec_acc_dt`` / ``prec_acc_dt1`` window.
SHALLOW_RAIN = "fields/rainsh"
INTERVAL_ACCUMULATORS = tuple(
    name + suffix for suffix in ("", "1")
    for name in ("prec_acc_c", "prec_acc_nc", "snow_acc_nc", "graup_acc_nc"))
PARENT_FILLED_TOTALS = (*STRIP_ACCUMULATORS, SHALLOW_RAIN, *INTERVAL_ACCUMULATORS)

#: The other totals WRF interpolates from the parent when a nest starts inside
#: the run: the radiation through the top and the ground (Registry ``rhdu``),
#: and the land's melted snow and runoff (``interp_mask_field``).  ACSNOW,
#: ACHFX, ACLHF, ACGRDFLX and SFCEVP start at zero there, as they do in WRF.
RADIATION_TOTALS = tuple("fields/ac" + name for name in RADIATION_BOUNDARY_FLUXES)
LAND_WATER_TOTALS = ("fields/acsnom", "fields/acrunoff", "fields/sfcrunoff", "fields/udrunoff")


def nest_only_totals(child_dc) -> bool:
    """Whether this nest keeps only the rain it made itself (``nest_accumulation_archive``)."""
    return bool(getattr(getattr(child_dc, "run", None), "nest_accumulation_archive", False))


def _domain_totals(state, *, writing=False):
    """``name -> array`` of a domain's totals as they stand now, or ``None`` for a state that keeps none.

    A domain that steps out of a store is read there, and ``writing`` asks
    for the arrays its next step takes up.  The breakage this prevents: the
    arrays on its state are those of the run's start, or one slab's, so a
    parent in tiles gave a moved nest nothing or old rain.
    """
    held = getattr(state, "__dict__", {})
    stream = held.get("_streamed_domain")
    if stream is not None:
        reader = None if writing else getattr(stream, "read_store", None)
        store = reader() if callable(reader) else stream.store
    else:
        store = held.get("_canonical_store")
    if store is not None:
        def of_store(name):
            key = name if "/" in name else "scratch/" + name
            return store[key] if key in store else None
        return of_store
    existing = getattr(state, "existing_scratch", None)
    if not callable(existing):
        return None

    def of_state(name):
        if name.startswith("fields/"):
            return (getattr(getattr(state, "physics", None), "fields", None) or {}).get(name[len("fields/"):])
        return existing(name)
    return of_state

#: What the receipt says the rule is.
STRIP_ACCUMULATION_RULE = (
    "accumulated precipitation on ground a nest arrives on mid-run, by a "
    "move or at a spawned nest's birth, starts from the parent's there "
    "(WRF SINT, the Registry 'd' interpolation med_interp_domain applies to "
    "exposed cells), not zero, so every cell of the nest holds the rain "
    "since the run began; a nest with no cumulus accumulator carries the "
    "parent's RAINC in RAINNC so the total is kept, and one with no shallow "
    "accumulator its RAINSH")


def parent_strip_accumulations(parent_node, child_dc,
                               slots, *, window=None) -> tuple[dict[str, np.ndarray], dict]:
    """The parent's accumulated precipitation on the child's new footprint.

    Returns ``(strip, receipt)``: ``strip`` maps each child slot in
    :data:`PARENT_FILLED_TOTALS` (of those ``slots`` names) to a host array of
    the child's full extent, WRF's SINT of the parent's same accumulator at
    the new placement; :func:`shift_continuation` takes its strip cells.
    The parent's RAINC goes into the child's RAINNC when the child keeps no
    RAINC (a nest that runs no cumulus scheme writes RAINC as zero), and its
    RAINSH when the child keeps no RAINSH, so the child's total is the
    parent's either way.  A parent that holds none of them (an idealized
    tree, a test double) seeds nothing, and the receipt says why.

    A parent whole on the card and one in host memory give the same words:
    both go through the card's kernel, one flat field at a time.  The
    host's SINT rounds alike but keeps numbers below the smallest normal
    one, which the card drops: snow totals of 1e-32 mm came out different.
    """
    given = set(slots)
    slots = [slot for slot in (*PARENT_FILLED_TOTALS, *RADIATION_TOTALS) if slot in given]
    receipt: dict[str, object] = {"rule": STRIP_ACCUMULATION_RULE,
                                  "seeded": [], "convective_in_rainnc": False,
                                  "shallow_in_rainnc": False}
    existing = _domain_totals(getattr(parent_node, "state", None)) if slots else None
    if existing is None:
        receipt["reason"] = ("the child carries no accumulator slot"
                             if not slots else
                             "the parent holds no scratch accumulators")
        return {}, receipt
    # Both host-importable: this runs, and is tested, where cupy is absent
    # (the NumPy SINT is the device kernel's host twin).
    from gpuwm.core.bucket_totals import MM_SLOTS, nest_size, whole
    from gpuwm.core.nest_interp import containing_donor_index, register_nest, sint

    sizes = {name: nest_size(parent_node.cfg.run, name) for name in ("bucket_mm", "bucket_j")}
    reg = register_nest(
        nri=child_dc.parent_grid_ratio, nrj=child_dc.parent_grid_ratio,
        i_parent_start=child_dc.i_parent_start,
        j_parent_start=child_dc.j_parent_start,
        child_nx=child_dc.run.nx, child_ny=child_dc.run.ny,
        parent_nx=parent_node.cfg.run.nx, parent_ny=parent_node.cfg.run.ny,
        stagger="", wrapper="interp")

    def parent_value(slot):
        # A parent array that is not the parent's whole mass grid (one
        # slab of it) is not the parent's rain: it seeds nothing rather
        # than interpolating a slab as if it were the domain, and the
        # receipt names it.
        value = existing(slot)
        if value is None:
            return None
        if tuple(value.shape[-2:]) != (int(reg.nyp), int(reg.nxp)):
            receipt.setdefault("not_parent_extent", {})[slot] = list(value.shape)
            return None
        # The parent's run total: what it emptied into its bucket counter is
        # rain the child's new ground has had too.
        counter, size = ((MM_SLOTS.get(slot), sizes["bucket_mm"]) if slot not in RADIATION_TOTALS
                         else ("i_" + slot[len("fields/"):], sizes["bucket_j"]))
        return value if counter is None or size is None else whole(value, existing(counter), size)

    strip: dict[str, np.ndarray] = {}
    def interpolate(value):
        kwargs = {"preparation": True, **({} if window is None else {"window": window})}
        if isinstance(value, np.ndarray):
            value = _to_card(value)
        if hasattr(value, "__cuda_array_interface__"):
            with value.device:
                return _host(sint(value, reg, **kwargs))
        return _host(sint(value, reg, **kwargs))

    for slot in slots:
        value = parent_value(slot)
        if value is None:
            continue
        strip[slot] = interpolate(value).astype(np.float32, copy=False)
    if "mp_rainnc" in slots:
        for slot, told in (("cu_rainc", "convective_in_rainnc"), (SHALLOW_RAIN, "shallow_in_rainnc")):
            other = None if slot in slots else parent_value(slot)
            if other is None:
                continue
            if slot in MM_SLOTS and sizes["bucket_mm"] is None:
                # Strict numerics: the nest has no counter for it, so the buckets go along in the amount.
                other = whole(other, existing(MM_SLOTS[slot]), getattr(parent_node.cfg.run, "bucket_mm", None))
            folded = interpolate(other).astype(np.float32)
            strip["mp_rainnc"] = (strip["mp_rainnc"] + folded
                                  if "mp_rainnc" in strip else folded)
            receipt[told] = True
    # Strict numerics keep WRF's exchange: the emptied amount and its counter
    # apart, the counter from the parent cell a nest cell lies in
    # (interp_fcni).  THE BREAKAGE THIS PREVENTS: the counters stood at zero
    # beside amounts that had been emptied, and feedback took the whole
    # buckets off the parent.
    for amount, size in (*((slot, "bucket_mm") for slot in MM_SLOTS), *((slot, "bucket_j") for slot in RADIATION_TOTALS)):
        counter = MM_SLOTS.get(amount) or "i_" + amount[len("fields/"):]
        if counter not in given or sizes[size] is not None or not getattr(parent_node.cfg.run, size, -1.) > 0:
            continue
        counts = existing(counter)
        if counts is None or tuple(counts.shape) != (int(reg.nyp), int(reg.nxp)):
            continue
        rows, columns = (np.clip(containing_donor_index(count, child_dc.parent_grid_ratio, start), 0, last - 1)
                         for count, start, last in ((child_dc.run.ny, child_dc.j_parent_start, int(reg.nyp)),
                                                    (child_dc.run.nx, child_dc.i_parent_start, int(reg.nxp))))
        if window is not None:
            rows, columns = rows[window[0]], columns[window[1]]
        strip[counter] = _host(counts)[np.ix_(rows, columns)]
    receipt["seeded"] = sorted(strip)
    return strip, receipt


def seed_other_totals(state, parent_node, child_dc, *, window=None) -> list[str]:
    """The radiation and land-water totals of a nest that stands on no ground of its own yet: the parent's there.

    For a nest that starts inside the run and for a move that shares no
    ground.  Any other move fills them with the rest of the ground's fields
    (gpuwm.ingest.moved_ground).
    THE BREAKAGE THIS PREVENTS: the totals began at zero, and with
    ``feedback = 1`` the outer grid's radiation and snow-melt totals under
    the nest fell to zero with them.
    """
    own, theirs = _domain_totals(state, writing=True), _domain_totals(getattr(parent_node, "state", None))
    if own is None or theirs is None:
        return []
    targets = {name: target for name, target in ((name, own(name)) for name in (
        *RADIATION_TOTALS, *("i_" + name[len("fields/"):] for name in RADIATION_TOTALS))) if target is not None}
    seeds, _ = parent_strip_accumulations(parent_node, child_dc, targets, window=window)
    land, parent_land = own("fields/xland"), theirs("fields/xland")
    if land is not None and parent_land is not None:
        from gpuwm.offline_child import surface_field_on_child
        full = (int(child_dc.run.ny), int(child_dc.run.nx))
        # WRF's mask is water against everything else, and XLAND says that.
        category = np.full(full, 2.0, np.float32)
        category[window if window is not None else (slice(None), slice(None))] = _host(land)
        for name in LAND_WATER_TOTALS:
            target, coarse = own(name), theirs(name)
            if target is None or coarse is None or coarse.shape != parent_land.shape:
                continue
            targets[name] = target
            seeds[name], _ = surface_field_on_child(
                name[len("fields/"):].upper(), _host(coarse), nri=int(child_dc.parent_grid_ratio),
                nrj=int(child_dc.parent_grid_ratio), i_parent_start=int(child_dc.i_parent_start),
                j_parent_start=int(child_dc.j_parent_start), child_landuse=category, parent_landuse=_host(parent_land),
                parent_ice=None, child_land=category < 1.5, child_lake=np.zeros(full, bool), window=window,
                identity={"ISWATER": 2, "ISICE": -1, "ISLAKE": -1})
    for name, value in seeds.items():
        targets[name][...] = _array_module(targets[name]).asarray(value).astype(targets[name].dtype, copy=False)
    return sorted(seeds)


def seed_birth_accumulations(state, parent_node, child_dc, *, window=None) -> dict:
    """The rain totals of a nest that starts inside the run: the parent's there, or zero for nest-only totals."""
    others = seed_other_totals(state, parent_node, child_dc, window=window)
    if not nest_only_totals(child_dc):
        own = _domain_totals(state, writing=True)
        targets = {} if own is None else {
            slot: target for slot, target in ((slot, own(slot)) for slot in (
                *PARENT_FILLED_TOTALS, "i_rainc", "i_rainnc")) if target is not None}
        seeds, receipt = parent_strip_accumulations(
            parent_node, child_dc, targets, window=window)
        for slot, value in seeds.items():
            targets[slot][...] = _array_module(targets[slot]).asarray(value)
        receipt.update(event='birth', other_totals=others)
        return receipt
    existing = getattr(state, "existing_scratch", None)
    slots = ([slot for slot in STRIP_ACCUMULATORS if existing(slot) is not None]
             if callable(existing) else [])
    for slot in slots:
        existing(slot)[...] = 0
    return dict(event="birth", rule="nest-only totals since birth", seeded=slots, other_totals=others,
                convective_in_rainnc=False, parent_precipitation=False)


def shift_continuation(captured: dict[str, np.ndarray],
                       plan, strip=None, ring: int = 0) -> dict[str, np.ndarray]:
    """Index-space shift of every captured array onto the new footprint.

    The overlap is a pure copy through ``plan.window`` -- the same
    arithmetic, and therefore the same cells, as the serialised-state
    transplant -- and the strip is the slot's cold value, or, for a slot
    ``strip`` names, that array's values there (a rain total on fresh
    ground: the parent's, or the nest-only archive's).  For those slots the
    cells of the old footprint's ``ring``-wide specified ring that land inside
    the new footprint take ``strip`` too: the nest never accumulated there.  A
    disjoint plan (nothing shared) cold-starts spatial fields. Domain
    clocks and calendars follow the nest even when it moves off its old grid.
    """
    from gpuwm.avgflx_contract import PERSISTENT as AVGFLX_PERSISTENT

    strip = strip or {}
    shifted: dict[str, np.ndarray] = {}
    for name, value in captured.items():
        xp = _array_module(value)
        # WRF mediation_nest_move calls start_domain with restart=false;
        # start_em clears the complete avgflx interval, including its count.
        if name in AVGFLX_PERSISTENT:
            shifted[name] = xp.zeros_like(value)
            continue
        if value.ndim < 2 or name in DOMAIN_TOTAL_SLOTS:
            # Domain clocks, calendars and totals have no horizontal axes.
            shifted[name] = xp.array(value, copy=True)
            continue
        cold = np.float32(PHYSICS_CONTINUATION_COLD_VALUES.get(name, 0.0))
        if name == 'fields/hbot':
            # WRF ETARA's empty-convection sentinel is KTE+1, not zero.
            cold = np.float32(captured['driver/rthratenlw'].shape[0] + 1)
        staged = xp.full_like(value, cold)
        seed = strip.get(name)
        if seed is not None and tuple(seed.shape) != tuple(value.shape):
            seed = None
        if seed is not None:
            seed = xp.asarray(seed)
            staged[...] = seed
        window = plan.window(value.shape)
        if window is not None:
            (dst_j, src_j), (dst_i, src_i) = window
            staged[..., dst_j, dst_i] = value[..., src_j, src_i]
            # The radiation totals do count in that ring, so their counters stay.
            if seed is not None and ring > 0 and not name.startswith("i_ac"):
                stale = _old_ring_inside(value.shape[-2:], window, ring)
                stale = xp.asarray(stale)
                staged[..., stale] = seed[..., stale]
        shifted[name] = staged
    return shifted


def new_placement_continuation(shifted: dict[str, np.ndarray]
                               ) -> dict[str, np.ndarray]:
    """What of a shifted continuation a move with NO OVERLAP restores.

    Nothing spatial: every column of the new placement is ground the nest
    did not hold, so its per-column driver state is the rebuilt driver's
    own initialization -- exactly a newborn nest's -- not a cold constant
    written over it.  What stays is what belongs to the DOMAIN rather than
    to a column (clocks and calendars, ``ndim < 2``) and the precipitation
    accumulators, which follow the same rule they follow on an overlap
    move's fresh strip (:func:`gpuwm.core.nest_accumulation.relocate`: the
    parent's totals; or, for nest-only totals, the nest's own archived ones
    where it has been before and zero where it has not).  A running extreme
    takes its start value too, because the nest's window goes on across the
    move.
    """
    return {name: value for name, value in shifted.items()
            if getattr(value, "ndim", 0) < 2 or name in PARENT_FILLED_TOTALS or name in DOMAIN_TOTAL_SLOTS
            or name in RUNNING_EXTREME_COLD_VALUES}


def _old_ring_inside(shape, window, ring: int) -> np.ndarray:
    """The new footprint's cells that were the old footprint's specified
    ring, the cells the nest's microphysics never touched."""
    from gpuwm.core.physics_inventory import spec_zone_ring_slices

    ny, nx = (int(n) for n in shape)
    old = np.zeros((ny, nx), dtype=bool)
    for section in spec_zone_ring_slices(ny, nx, int(ring)):
        old[section] = True
    (dst_j, src_j), (dst_i, src_i) = window
    stale = np.zeros((ny, nx), dtype=bool)
    stale[dst_j, dst_i] = old[src_j, src_i]
    return stale


def accumulation_ring(run) -> int:
    """The specified ring width the nest's microphysics skips: WRF's
    ``spec_zone`` on a specified or nested domain, else 0
    (gpuwm/core/microphysics.py ``_ring_guard_slices``)."""
    if not (getattr(run, "specified", False) or getattr(run, "nested", False)):
        return 0
    return max(int(getattr(run, "spec_zone", 0) or 0), 0)


def restore_continuation(state, driver,
                         shifted: dict[str, np.ndarray]) -> dict[str, object]:
    """Write the shifted continuation onto the rebuilt child, in place.

    The driver's ``cu_*``/``mp_*`` members alias the state's canonical
    scratch slots (gpuwm/io/restart.py driver-alias classification), so
    writing ``state.scratch(slot)[...]`` updates the driver's own arrays
    with no second copy.  W0AVG is re-bound the way the restart restore
    binds it: the array attaches to the adapter and ``_history_state``
    points at the NEW state, so the adapter's identity check does not
    re-zero the history on its next due call.
    """
    moved: list[str] = []
    cold_only: list[str] = []
    cold_flags = []
    for slot in continuation_slots():
        staged = shifted.get(slot)
        if staged is None:
            continue
        target = state.scratch(staged.shape, slot, dtype=staged.dtype)
        if hasattr(target, "__cuda_array_interface__"):
            import cupy as cp

            target[...] = cp.asarray(staged)
        else:
            target[...] = staged
        moved.append(slot)
        cold_flags.append((slot, staged.any()))
    from gpuwm.io.restart import DRIVER_HELD_FORCING_ATTRS

    for name in sorted(DRIVER_HELD_FORCING_ATTRS):
        key = f"held/{name}"
        staged = shifted.get(key)
        if staged is None:
            continue
        target = getattr(driver, name, None)
        if target is None or target.shape != staged.shape:
            raise ValueError(f"relocated PBL carrier {key} has no matching target")
        if hasattr(target, "__cuda_array_interface__"):
            import cupy as cp

            target[...] = cp.asarray(staged)
        else:
            target[...] = staged
        moved.append(key)
        cold_flags.append((key, staged.any()))
    from gpuwm.io.restart import pbl_raw_manifest, pbl_diagnostic_manifest

    raw_targets = {**pbl_raw_manifest(driver), **pbl_diagnostic_manifest(driver)}
    from gpuwm.gfdleta_contract import GFDLETA_FIELDS
    for name in (*GFDLETA_FIELDS, "nday", "nyear", "rainsh"):
        value = getattr(driver, "fields", {}).get(name)
        if value is not None:
            raw_targets[f"fields/{name}"] = value
    for name in ("rthratenlw", "rthratensw"):
        value = getattr(driver, name, None)
        if value is not None:
            raw_targets[f"driver/{name}"] = value
    for key, target in raw_targets.items():
        staged = shifted.get(key)
        if staged is None or key in moved:
            continue
        if tuple(target.shape) != tuple(staged.shape):
            raise ValueError(f"relocated physics carrier {key} has no matching target")
        if hasattr(target, "__cuda_array_interface__"):
            import cupy as cp

            target[...] = cp.asarray(staged)
        else:
            target[...] = staged
        moved.append(key)
        cold_flags.append((key, staged.any()))
    w0avg_moved = False
    from gpuwm.io.restart import CUMULUS_CALLABLE_ARRAYS
    adapter = getattr(driver, "cumulus_callable", None)
    for name in sorted(CUMULUS_CALLABLE_ARRAYS):
        key = f"cumulus/{name}"
        staged = shifted.get(key)
        if staged is None or adapter is None:
            continue
        current = getattr(adapter, name, None)
        if (current is not None and tuple(current.shape) == tuple(staged.shape)
                and current.dtype == staged.dtype):
            _array_module(current).copyto(current, _array_module(current).asarray(staged))
        else:
            sample = getattr(state, "w", staged)
            setattr(adapter, name, _array_module(sample).array(staged, copy=True))
        adapter._history_state = state
        # The rebuilt clock has passed the outgoing sample. The next due
        # call adds a new sample and preserves every retained cloud carrier.
        adapter._history_time = None
        if name == "w0avg":
            w0avg_moved = True
        else:
            moved.append(key)
            cold_flags.append((key, staged.any()))
    if cold_flags:
        # One small diagnostic transfer, rather than a synchronization for
        # every carried physics array.
        xp = next((_array_module(flag) for _, flag in cold_flags
                   if hasattr(flag, "__cuda_array_interface__")), np)
        flags = _host(xp.stack([flag for _, flag in cold_flags]))
        cold_only = [name for (name, _), flag in zip(cold_flags, flags) if not flag]
    return {
        "registry": "gpuwm.io.restart.SERIALIZED_SCRATCH_SLOTS"
                    " + CUMULUS_CALLABLE_ARRAYS + DRIVER_HELD_FORCING_ATTRS",
        "slots_moved": moved,
        "slots_all_cold": cold_only,
        "w0avg_moved": w0avg_moved,
    }


# ---------------------------------------------------------------------------
# The surface-radiation carriers
# ---------------------------------------------------------------------------
#
# WHY THIS EXISTS (test host B GPU campaign, 2026-08-24).  A relocation
# rebuilds the moved child's physics driver from cold
# (`gpuwm.runtime.rebuild_child_driver_from_land_state` ->
# `initialize_physics`), which allocates a fresh buffer for every
# radiative carrier and seeds a fresh CarrierContract in which glw and
# swdown are `unwritten`.  Neither the buffers nor the ledger were in
# any carry set, so after every accepted move the moved domain's
# radiation provenance read "nothing has ever written this buffer" and
# the first surface call before the next due radiation call refused:
#
#   CarrierContractError: GLW (downward longwave at the surface, W m-2)
#   has no producer, and Noah (sf_surface_physics=2) is about to consume
#   it at model second 360.
#
# MEASURED, one forecast hour per arm on a real GFS case: relocation off
# with radt = 12 min passed; relocation on with radt = 12 min refused at
# the first move; relocation on with radt = 6 min -- aligned so a
# radiation call fell due on the very step the 360 s move landed on --
# passed with five executed moves.  Under the wizard's shipped defaults
# ANY relocation cadence shorter than the radiation interval refused at
# the first move.  The producer guard is correct; the transplant was
# short by exactly this inventory.
#
# THE RULE, so this inventory cannot rot either: the carried set is
# DERIVED from `radiation_carriers.CONSUMER_CARRIERS`, the same matrix
# the refusal reads to decide what a land-surface scheme eats.  A
# carrier added to that matrix tomorrow moves across relocations the day
# it is added.
#
# WHAT MOVES, in two halves that must both move or neither is worth
# anything.  The BUFFERS shift in index space through the same plan
# window as the serialised state, and the freshly exposed strip takes
# the nearest same-landmask-class donor inside the overlap -- the
# identical `DonorFillPlan` the land-surface continuation fields take,
# because a carrier is exactly that kind of field: consumed every
# surface step, produced only on the radiation cadence.  A zero strip
# would be a fabricated flux and a cold-start strip would be the
# allocation fill the contract exists to refuse.  The LEDGER moves
# VERBATIM -- source and last-write model time both -- because the
# second half of the same guard is a staleness test against
# (radiation cadence + one step), and re-stamping the move time would
# blind it: the transplanted flux really is as old as the outgoing
# child's, and saying so is what keeps "a producer that stopped"
# detectable across a move.


def relocatable_carriers() -> tuple[str, ...]:
    """The surface-radiation carriers a relocation carries.

    The consumer matrix, and nothing hand-listed beside it: whatever a
    land-surface scheme is checked for before it consumes is exactly
    what a relocation has to keep, which is the same single-list
    principle :func:`continuation_slots` and
    :func:`gpuwm.core.nest_relocation.relocatable_attrs` apply.
    """
    from gpuwm.core.radiation_carriers import CONSUMER_CARRIERS

    names: set[str] = set()
    for carriers in CONSUMER_CARRIERS.values():
        names.update(carriers)
    return tuple(sorted(names))


def relocated_radiation_fields() -> tuple[str, ...]:
    """The carriers, and what slope_rad holds beside SWDOWN between radiation calls."""
    from gpuwm.core.topo_radiation import HELD_FIELDS

    return relocatable_carriers() + HELD_FIELDS


def relocated_scheme_fields() -> tuple[str, ...]:
    """What the boundary-layer, surface-layer and land schemes keep between steps.

    They live in ``driver.fields`` beside the carriers.  A rebuilt driver
    starts them cold: MYNN's turbulence spun up again from zero over the whole
    nest at every move, and radiation, which takes MYNN's cloud from the same
    fields, saw a clear sky until its next call.
    """
    from gpuwm.core import physics_inventory as inventory
    from gpuwm.core.noahmp_runtime import NOAHMP_GROUNDWATER_2D, NOAHMP_STATE_2D
    from gpuwm.core.ruc_runtime import RUC_STATE_2D, RUC_STATE_3D

    return tuple(dict.fromkeys((
        *inventory.MYNN_PBL_STATE_3D, *inventory.MYJ_PBL_STATE_3D,
        *inventory.EEPS_PBL_STATE_3D, *inventory.MFSHCONV_STATE_3D,
        *inventory.UWPBL_STATE_FULL, *inventory.UWPBL_STATE_2D,
        *inventory.UWPBL_HELD_3D, *inventory.TEMF_PBL_STATE_3D,
        *inventory.TEMF_PBL_STATE_2D, *inventory.TEMF_SFCLAY_STATE_2D,
        *inventory.BOULAC_STATE_3D, *inventory.UWSHCU_STATE_2D,
        *inventory.GBMPBL_STATE_3D, *inventory.KEPS_STATE_3D,
        "exch_h", "exch_m", "pblh", "kpbl",
        "hfx", "qfx", "lh", "mol", "rmol", "zol", "wstar",
        *RUC_STATE_2D, *RUC_STATE_3D,
        *(name for name in (*NOAHMP_STATE_2D, *NOAHMP_GROUNDWATER_2D)
          if name not in NOAHMP_START_COLUMN),
        *relocated_totals())))


#: What Noah-MP's own start builds from a cell's snow and vegetation.  The nest's own on kept ground
#: (gpuwm.ingest.moved_ground.capture_columns); on new ground what NOAHMP_INIT makes of the parent's snow there, as WRF
#: at a move.  THE BREAKAGE THIS PREVENTS: these came from the nearest old column and SNOW from the parent, so 1163 new
#: cells had up to 58 mm more or less in their layers than SNOW said, and the run stopped at the first step after the
#: move with "Water budget problem in NOAHMP LSM: the model is gaining water".
NOAHMP_START_COLUMN = frozenset({"isnowxy", "zsnsoxy", "tsnoxy", "snicexy", "snliqxy", "sneqvoxy", "xsaixy", "pgsxy"})


def relocated_totals() -> tuple[str, ...]:
    """Running totals in ``driver.fields``: new ground takes the parent's (gpuwm.ingest.moved_ground), as rain does."""
    from gpuwm.core.physics_inventory import (
        RADIATION_BOUNDARY_FLUXES, SURFACE_ENERGY_ACCUMULATORS)

    return (*("ac" + name for name in RADIATION_BOUNDARY_FLUXES),
            *SURFACE_ENERGY_ACCUMULATORS, "sfcrunoff", "udrunoff", "acrunoff",
            "acsnow", "acsnom", "snowfallac", "sfcevp", "potevp")


def capture_carriers(driver, *, store=None, scalars=None, on_card=True) -> dict[str, object]:
    """Copies of the outgoing child's carriers, plus its ledger.

    Called from the preparer's ``capture_outgoing`` seam while the
    outgoing child is still whole.  A carrier the configuration never
    allocated is simply not captured -- a Noah run has no GSW to move --
    and a driver assembled without a contract yields ``None``, which the
    restore side reports rather than papers over.  ``on_card=False`` keeps
    the schemes' fields in host memory: a dozen have every model level.
    """
    fields: dict[str, np.ndarray] = {}
    contract = None
    if driver is not None:
        driver_fields = getattr(driver, "fields", None) or {}
        for name in relocated_radiation_fields():
            value = driver_fields.get(name)
            if value is not None:
                if store is None:
                    fields[name] = _capture(value)
                else:
                    key = "fields/" + name
                    if key not in store:
                        raise ValueError(f"streamed radiation is missing canonical carrier {key}")
                    fields[name] = _host(store[key]).copy()
        for name in relocated_scheme_fields():
            value = driver_fields.get(name)
            if store is not None:
                value = store.get("fields/" + name)
            if name not in fields and getattr(value, "ndim", 0) >= 2:
                fields[name] = _capture(value, on_card)
        carriers = getattr(driver, "carriers", None)
        if carriers is not None and store is None:
            contract = carriers.state()
    if store is not None:
        if scalars is None:
            raise ValueError("streamed radiation capture requires canonical scalar carriers")
        from copy import deepcopy
        contract = deepcopy(scalars.get("carriers"))
    return {"fields": fields, "contract": contract}


def shift_carriers(captured: dict[str, np.ndarray], plan,
                   fill, ground=None) -> dict[str, np.ndarray]:
    """Index-space shift of every captured carrier, strip donor-filled.

    ``ground`` (:class:`gpuwm.ingest.moved_ground.ParentGround`) then puts
    the parent's value on the strip for every carrier the parent holds.

    ``fill`` is the move's own :class:`~gpuwm.ingest.relocation_init.
    DonorFillPlan` -- the one the land-surface continuation fields
    already ride -- so a carrier and the skin temperature it drives
    arrive on the fresh strip from the SAME donor column.  It is a
    required argument, not an optional one: there is no admissible
    degraded fill for a flux, and a strip left at zero is the fabricated
    measurement the carrier contract exists to refuse.
    """
    if fill is None:
        raise ValueError(
            "shift_carriers requires the move's donor fill plan; a "
            "radiation carrier consumed on the freshly exposed strip has "
            "no cold value -- zero is a fabricated flux and the "
            "allocation fill is what the carrier contract refuses -- so "
            "the strip must come from a real donor column")
    shifted: dict[str, np.ndarray] = {}
    totals = frozenset(relocated_totals())
    donors = _host(fill.donor_flat).ravel()
    strip = np.flatnonzero(donors != np.arange(donors.size))
    for name, value in captured.items():
        if value.ndim < 2:
            # The call's solar declination: one number for the whole nest.
            shifted[name] = value
            continue
        staged = _array_module(value).zeros_like(value)
        window = plan.window(value.shape)
        if window is None:
            continue
        (dst_j, src_j), (dst_i, src_i) = window
        staged[..., dst_j, dst_i] = value[..., src_j, src_i]
        if isinstance(staged, np.ndarray) and staged.shape[-2:] == fill.donor_flat.shape:
            if name not in totals:
                flat = staged.reshape(staged.shape[:-2] + (-1,))
                flat[..., strip] = flat[..., donors[strip]]
            shifted[name] = staged
        else:
            shifted[name] = staged if name in totals else fill.apply(staged)
        if ground is not None:
            # New ground, and the old edge ring, from the parent's ground of the same kind where it holds the field
            # (gpuwm/ingest/moved_ground.py); the nearest old column above is kept for the rest.
            ground.fill(name, shifted[name])
    return shifted


def restore_carriers(driver, shifted: dict[str, np.ndarray],
                     contract) -> dict[str, object]:
    """Write the shifted carriers and their provenance onto the rebuilt child.

    The buffers land in the driver's own ``fields`` mapping, which is
    the same storage the radiation seam writes and the consumption check
    reads, so there is no second copy to disagree with.  The ledger is
    re-established through :meth:`~gpuwm.core.radiation_carriers.
    CarrierContract.restore`, the restart layer's own entry point, with
    the outgoing child's model times intact.
    """
    moved: list[str] = []
    absent: list[str] = []
    fields = getattr(driver, "fields", None)
    fields = {} if fields is None else fields
    for name in dict.fromkeys(relocated_radiation_fields() + relocated_scheme_fields()):
        staged = shifted.get(name)
        if staged is None:
            continue
        target = fields.get(name)
        if target is None:
            absent.append(name)
            continue
        if tuple(target.shape) != tuple(staged.shape):
            from gpuwm.core.nest_relocation import RelocationRefusal

            raise RelocationRefusal(
                f"carrier {name!r} is {tuple(staged.shape)} on the "
                f"outgoing child and {tuple(target.shape)} on the "
                "incoming one; a relocation changes position, never "
                "extent")
        if hasattr(target, "__cuda_array_interface__"):
            import cupy as cp

            target[...] = cp.asarray(staged, dtype=target.dtype)
        else:
            target[...] = staged.astype(target.dtype, copy=False)
        moved.append(name)
    carriers = getattr(driver, "carriers", None)
    restored = False
    if carriers is not None and contract is not None:
        carriers.restore(contract)
        restored = True
    return {
        "matrix": "gpuwm.core.radiation_carriers.CONSUMER_CARRIERS",
        "restored": True,
        "carriers_moved": moved,
        "carriers_absent": absent,
        "ledger_restored": restored,
        "ledger": {} if contract is None else {
            name: dict(row) for name, row in sorted(contract.items())},
    }


__all__ = [
    "DOMAIN_TOTAL_SLOTS", "FOOTPRINT_SLOTS",
    "PHYSICS_CONTINUATION_COLD_VALUES", "STRIP_ACCUMULATION_RULE",
    "PARENT_FILLED_TOTALS", "RUNNING_EXTREME_COLD_VALUES", "STRIP_ACCUMULATORS", "W0AVG_KEY",
    "accumulation_ring", "capture_carriers", "capture_continuation",
    "continuation_slots", "nest_only_totals", "new_placement_continuation",
    "parent_strip_accumulations", "prime_coordinate_reference",
    "relocatable_carriers", "relocated_radiation_fields", "relocated_scheme_fields",
    "relocated_totals", "restore_carriers", "restore_continuation",
    "seed_birth_accumulations", "seed_other_totals", "shift_carriers", "shift_continuation",
]
