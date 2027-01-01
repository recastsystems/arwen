"""The FULL cross-step carrier set, for streaming a physics-on domain.

Milestone one streamed :data:`gpuwm.state_serialization_contract.
STATE_SERIALIZED_ATTRS` -- 9 arrays dry, 32.3 B/cell -- and
:func:`tilestream.driver.assert_streaming_inventory_complete` proved that set
was the whole cross-step state.  With physics on it is not, and the proof
does not notice, for a structural reason worth stating plainly:

    that check refills the streamed fields and then compares
    ``harness.hash_field_map``, which walks STATE_SERIALIZED_ATTRS.  Anything
    carried in ``state._scratch`` or on ``state.physics`` is invisible to
    BOTH halves -- never refilled, so it stays dirty; never compared, so the
    dirt never shows.  At ``moist=True, mp_physics=10`` it returns PASS while
    ``scratch/mp_rainnc`` and ``driver/pending_rainbl`` are demonstrably
    carried and not streamed.  At any rung with ``physics_enabled(cfg)`` it
    does not run at all: it builds its probe states with
    ``harness.make_state``, which attaches no ``PhysicsDriver``, so
    ``dycore.step`` raises before the comparison.

WHERE THE CARRIED STATE ACTUALLY LIVES
--------------------------------------
``gpuwm/core/model.py:838`` calls ``step(node.state, node.cfg.run, ...)`` and
nothing else, so physics is a config change -- but the state physics carries
is NOT all on the ``DomainState``.  Four places hold it:

===========================  ==========================================
``state.<attr>``             STATE_SERIALIZED_ATTRS (prognostics, moist
                             species, h_diabatic, tke, effective radii)
``state._scratch[slot]``     restart.SERIALIZED_SCRATCH_SLOTS -- the
                             ``mp_*`` precipitation accumulators and the
                             Kain-Fritsch ``cu_*`` persistence (NCA
                             timers, held rates, RAINC)
``state.physics.<attr>``     held coupled tendencies (pbl/radiation/
                             cumulus), ``rthratenlw``/``rthratensw``,
                             ``_pending_rainbl``, and the ``fields`` dict
                             -- 88 to 162 surface/soil/snow/PBL arrays
``state.physics.<scheme>``   KF's ``w0avg``, legacy-RRTMG's ``_o33d_grid``
===========================  ==========================================

``gpuwm/io/restart.py`` already classifies every one of them, and its
classification is ENFORCED: ``_driver_manifest`` raises
``RestartManifestError`` for any driver attribute that is neither serialized
nor rebuilt, and ``state_manifest`` does the same for state attributes.  So
this module does not build a list.  It CALLS restart's manifest builders and
uses the result.  A field added to gpuwm tomorrow appears here the day it is
added, and an unclassified one raises instead of being silently dropped.

MEASURED (512^2 x 49, allocation read off live states; see
scratchpad .../arwen-offload/physics)

===========================================  ======  =========  ======
configuration                                arrays  B/cell     vs dry
===========================================  ======  =========  ======
dry (milestone one)                               9      32.26   1.00x
mp10 Morrison -- state/* only                    25      96.26   2.98x
mp10 Morrison -- full carrier set                138     180.96   5.61x
+ km_opt=4, MM5 sfclay, YSU, Noah                139     184.96   5.73x
+ RRTMGP radiation                               139     184.96   5.73x
+ Kain-Fritsch  (= configs/real74_d01.toml)      154     229.29   7.11x
full + MYNN                                      172     269.94   8.37x
full + Noah-MP                                   210     234.84   7.28x
full + MYNN + Noah-MP                            228     275.49   8.54x
full + NSSL mp18 + MYNN + Noah-MP                234     291.65   9.04x
===========================================  ======  =========  ======

The heaviest configuration that runs in this checkout is 291.65 B/cell,
9.04x the dry milestone and 2.43x the 120.2 B/cell of the heaviest
config previously surveyed.  ``mp_physics=28`` cannot be measured here --
``gpuwm_data/data/thompson/tables/freezeH2O.dat`` is absent from the public
repository --
but its ALLOCATION is 271.65 B/cell in the MYNN+Noah-MP stack, below mp18.

FIVE THINGS THAT ARE NOT ARRAYS
-------------------------------
1. ``state.elapsed_seconds`` decides every physics cadence.
   ``PhysicsDriver.compute`` (gpuwm/core/physics.py:3399) computes
   ``itimestep = floor(elapsed/dt + 0.5) + 1`` and every due test
   (``_radiation_step_due``, ``_surface_pbl_step_due``,
   ``_cumulus_step_due``) is a function of it.  ``dycore.step`` advances it
   by ``dt`` per call (dycore.py:2474), so a tile buffer reused for k tiles
   in a sweep advances k*dt while the DOMAIN advances dt.  Two tiles in the
   same sweep then evaluate different due flags and integrate different
   physics.  :func:`set_carrier_scalars` exists to stop that.
2. ``driver.call_counts`` / ``ysu_nan_guard_fires`` /
   ``microphysics_updates``.  ``microphysics_updates == 0`` is the
   documented "first call" authority for NSSL mp18 and gates whether RRTMGP
   trusts the effective radii (rrtmgp.py:1973), so it is not a diagnostic.
3. ``driver.carriers`` -- the surface-radiation carrier contract's
   records (:mod:`gpuwm.core.radiation_carriers`): per carrier, who wrote
   it and at what model second.  The freshness law reads it immediately
   before every land-surface call, and a tile buffer's OWN records
   describe the buffer's build, not the domain: a fresh ``TiledRun`` at
   domain hour N would otherwise consume hour-N fields under stamps from
   the buffer's local t=0 and refuse the run as stale
   (MEASURED: the 2.0 streamed twin died at model second 3620, first
   step of its second frame).  :func:`carrier_scalars` carries the
   records with the clock; :func:`set_carrier_scalars` restores them
   through :func:`merge_carrier_records`.
4. The step counter a microphysics adapter keeps on the state itself
   (:data:`SCHEME_STEP_COUNTERS`): P3's ``p3_itimestep`` and the spectral
   bin scheme's ``fast_sbm_itimestep``.  Both schemes do something on the
   first step alone, and a buffer that served tile 1 of the first sweep
   would call tile 2's first step its second.
5. ``refl_10cm_due``, threaded into ``step()`` by the model's own caller.
   MEASURED trajectory-inert (four steps, True vs False, identical carrier
   digest ``492581bfa65bdd2b``) -- but it must still be uniform across
   tiles, and the stash raises ``REFL_10CM stash was not consumed before
   reuse`` if set on consecutive steps with no output consumer.

THE SOIL/SNOW CARRIERS: SUPPORTED, BUT ONLY IF YOU PASS ``nz``
--------------------------------------------------------------
Noah's soil arrays lead with 4, Noah-MP's snow arrays with 3 and ``zsnsoxy``
with 7 -- none of them ``nz`` or ``nz+1``.  ``gather`` carries them: they are
horizontal windows whose leading axis is not vertical, the easiest case the
transport has, and the whole leading axis rides along untouched.

It is OPT-IN, and the switch is passing ``nz`` explicitly::

    driver.run_tiled(store, cfg, ..., nz=int(cfg.nz),
                     inventory_fn=physics_inventory.carrier_inventory)

``gather.gather_tile`` sets ``layers_ok = nz is not None``.  WITHOUT ``nz``
the transport must assume every leading axis is vertical -- it has nothing
else to go on -- so ``classify`` refuses the soil arrays and
``domain_extents`` raises rather than inferring ``nz = 3`` from a soil layer
count.  That refusal is the transport protecting itself, NOT a missing
capability, and :func:`unsupported_shapes` reports the same thing under the
same rule.

This distinction has already cost real time: a measurement lane read an
earlier version of this docstring -- which said these were "hard failures
today" -- called the transport without ``nz``, reproduced the refusal, and
reported that full physics could not be streamed on any machine.  The gate
streams all 229 carriers of ``full+MYNN+Noah-MP`` bit-exact against a
monolithic run and has since commit 9add26a; see ``test_gate.physics_case``,
which passes ``nz=int(cfg.nz)`` for exactly this reason.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Mapping

import numpy as np

from gpuwm.core import storm_scale_fast
from tilestream.nudging_windows import leased
from gpuwm.core import streaming as _streaming


__all__ = [
    "CarrierIncompleteError",
    "GeographyNotTileable",
    "assert_buffer_reuse_clean",
    "assert_carrier_inventory_complete",
    "assert_tileable_geography",
    "carrier_bytes_per_cell",
    "carrier_inventory",
    "carried_only_carriers",
    "carrier_manifest",
    "carrier_scalars",
    "checkpointed_carriers",
    "is_absent_tolerant",
    "is_checkpointed",
    "default_builder",
    "field_digests",
    "geography_report",
    "load_carriers",
    "merge_carrier_records",
    "set_carrier_scalars",
    "snapshot_carriers",
    "streaming_inventory",
    "streaming_manifest",
    "streaming_only_members",
    "unsupported_shapes",
]


class CarrierIncompleteError(RuntimeError):
    """Cross-step state exists that the candidate streaming set misses."""


class GeographyNotTileable(RuntimeError):
    """Horizontally-varying setup a rebuilt tile would get wrong."""


# --------------------------------------------------------------------------
# the manifest
# --------------------------------------------------------------------------

def _restart_module():
    """``gpuwm.io.restart``, imported at call time.

    ``tilestream`` is importable without ``gpuwm.io`` being imported first
    and every other reference in this module is a local import for that
    reason; this one runs once, at class-definition time for the alias
    below.
    """
    from gpuwm.io import restart

    return restart


#: Cross-step accumulators that the RESTART manifest deliberately CLASSIFIES
#: AS REBUILT and that a STREAMED domain must carry anyway.
#:
#: The two questions are not the same question, and this set is the whole of
#: the difference.  ``gpuwm/io/restart.py`` puts the storm-tracking windows
#: (``uh_follow_window`` / ``uh_spawn_window``) in ``REBUILT_SCRATCH_SLOTS``
#: for a reason that is right: a window means "max since that consumer last
#: looked", and a checkpoint cannot know when the consumer will next look, so
#: carrying the number across a restart would restore a window measured
#: against a boundary that no longer exists.  They restart EMPTY, on purpose.
#:
#: But they are folded EVERY STEP beside UP_HELI_MAX (gpuwm/core/uh_diag.py:
#: update_up_heli_max), by exactly the same read-modify-write running-max
#: operator -- so between two steps they are carried state, and a transport
#: that drops them is not restarting a window, it is CORRUPTING one.  Left
#: out, a tile buffer folds whatever tiles it happened to serve into its own
#: private plane, nothing is ever scattered back, and the domain-wide plane
#: the storm tracker reduces is the one the state was attached with: all
#: zeros for the life of the run.  The nest then never moves, and the reason
#: it never moves appears nowhere -- there is no NaN, no shape error and no
#: refusal, because a plane of zeros is a legal plane.
#:
#: Only allocated when ``nwp_diagnostics = 1`` (state.py:706-720), so a
#: configuration without the diagnostic streams byte-for-byte what it
#: streamed before this set existed.
#: ONE NAME FOR ONE SET.  feat-uh-accum reached the same conclusion from the
#: other end and put the classification in ``gpuwm/io/restart.py`` beside the
#: two classes it is the complement of -- ``CARRIED_SCRATCH_SLOTS``, read
#: through ``restart.carried_scratch_manifest`` -- which is where it belongs,
#: because that is the file whose three classes have to be exhaustive.  This
#: name is kept as an ALIAS of it rather than as a second literal: two
#: independently-maintained lists of the same slots is exactly how a future
#: accumulator gets carried by the sweep and dropped by the manifest.
STREAMED_ONLY_SCRATCH_SLOTS: tuple[str, ...] = tuple(
    sorted(_restart_module().CARRIED_SCRATCH_SLOTS))


def carrier_manifest(state) -> dict[str, object]:
    """``{key: device array}`` over every cross-step carrier ``state`` owns.

    Keys are the restart file's own member names -- ``state/thp``,
    ``scratch/mp_rainnc``, ``driver/pbl_tendencies/ru``, ``fields/ust``,
    ``cumulus/w0avg``, ``radiation/o33d_grid`` -- so a mismatch against a
    checkpoint is readable.  This IS the streaming inventory for a
    physics-on domain; :func:`assert_carrier_inventory_complete` is the
    proof, and :func:`assert_buffer_reuse_clean` is the independent
    cross-check that nothing outside it is shared between tiles.

    Two entries are allocated LAZILY on first use -- Kain-Fritsch's
    ``cumulus/w0avg`` (gpuwm/core/kf.py:335) is the one that bites -- so a
    manifest taken at t=0 is SHORTER than one taken after a step.  Take it
    from a state that has run one step, or a host store sized from it will
    be missing a field that later appears.

    THE CHECKPOINT MANIFEST IS NOT QUITE THE CARRIER SET, and the difference
    cost a diagnostic its meaning.  ``restart._scratch_manifest`` keeps only
    the ``serialize`` class, because that is what goes in a file.  A slot can
    be genuine cross-step state and still be deliberately absent from a
    checkpoint -- the two ``nwp_diagnostics`` tracker windows are exactly
    that -- and with only ``serialize``/``rebuild`` to say it in they were
    filed ``rebuild``, which this function then read as "not carried".  They
    were therefore never in the store: each tile buffer accumulated its own
    window over whatever tiles it happened to serve.
    ``restart.CARRIED_SCRATCH_SLOTS`` is the third class and
    ``carried_scratch_manifest`` is its manifest; the restart stream is
    untouched.  ``tilestream/test_uh_stream.py`` is the gate and its
    ``carry_windows=False`` control reproduces the old set.

    Equivalently: it is the restart manifest PLUS
    :data:`STREAMED_ONLY_SCRATCH_SLOTS` -- the one place where "what a
    checkpoint carries" and "what a sweep must carry" genuinely differ.  That
    name is feat-moving-nest-stream's for the same two slots and is kept as an
    alias of ``restart.CARRIED_SCRATCH_SLOTS``, which is where the
    classification lives so that restart.py's three scratch classes stay
    exhaustive.
    """
    from gpuwm.io import restart

    manifest: dict[str, object] = {}
    # Evolved Registry-u setup is owned by geography, serialized separately
    # at a checkpoint. It must never become a tile-scattered prognostic.
    manifest.update({key: value for key, value in restart.state_manifest(state).items()
                     if not key.startswith(("feedback_base/", "feedback_geography/"))})
    manifest.update(restart._scratch_manifest(state))
    manifest.update(restart.carried_scratch_manifest(state))
    # A fixed-frame nest archive is restart state but is not a tile field.
    # Sweeping it would both crop its Earth coordinates and copy it per step.
    from gpuwm.core.nest_accumulation import is_archive_slot
    manifest = {k: v for k, v in manifest.items()
                if not (k.startswith('scratch/') and is_archive_slot(k[8:]))}
    driver = getattr(state, "physics", None)
    if driver is not None:
        # The rivers are the domain's and stay in one piece; no window carries them (gpuwm.hydro.windows).
        manifest.update({k: v for k, v in restart._driver_manifest(driver,streaming=True,state_shape=state.p.shape).items()
                         if not k.startswith("hydro/")})
    # A standalone adapter's host ozone output is restart-only; a tree's
    # explicit device owner is a swept field under the same checkpoint key.
    for slot in restart.RESTART_ONLY_DRIVER_SLOTS:
        # A tree's shared ozone field is a real device carrier; standalone
        # legacy adapter output retains its historical restart-only role.
        if slot == "radiation/o33d_grid" and getattr(driver, "o3rad", None) is not None:
            continue
        manifest.pop(slot, None)
    return manifest


def carrier_inventory(obj, names=None) -> dict[str, object]:
    """``{carrier key: array}`` for a state, a host store or a mapping.

    The physics analogue of :func:`tilestream.gather.inventory`, and the
    function a physics-on :func:`tilestream.driver.run_tiled` is handed as
    its ``inventory_fn``.  Keys are the restart member names, so the store
    and the tile state address the same field by the same string --
    ``gather.inventory``'s ``getattr(state, name)`` cannot reach
    ``state._scratch['mp_rainnc']`` or ``state.physics.fields['ust']`` at
    all, which is precisely why milestone one's inventory silently excluded
    them.

    Keys come back SORTED, so two independently built states, a store and a
    shadow all enumerate in the same order and a
    :class:`tilestream.gather.TilePlan` built against one is valid against
    another.
    """
    inner = getattr(obj, "arrays", None)
    if isinstance(inner, dict):
        obj = inner
    if isinstance(obj, Mapping):
        source: Mapping = obj
    else:
        source = carrier_manifest(obj)
    keys = sorted(source) if names is None else list(names)
    out: dict[str, object] = {}
    for key in keys:
        value = source.get(key) if hasattr(source, "get") else source[key]
        if value is not None:
            out[key] = value
    return out


#: Where simulated reflectivity lives once a step has computed it.
#:
#: THE PUBLISHED KEY, NOT A SPELLING OF IT.  ``gpuwm.core.streaming`` owns
#: the ``refl_10cm`` handoff for every streamed route in the tree -- the
#: key, the priming that allocates the slot, the inventory rule that carries
#: it and the post-step hook that clears each tile's one-frame stash -- and
#: this package re-exports its name rather than typing the string again.
#: Audit R-052 found the string typed out in two more modules of this
#: package beside the one that owns it, and
#: a store built by one of them while the sweep was configured by another is
#: how a computed field came to be thrown away.
REFL_KEY = _streaming.REFL_STORE_KEY


def carrier_inventory_with_refl(obj, names=None) -> dict:
    """:func:`carrier_inventory` plus the ``refl_10cm`` scratch slot.

    ``refl_10cm`` is not a restart member, so :func:`carrier_manifest` --
    which is the restart manifest -- does not name it, and a streamed run
    built on the bare :func:`carrier_inventory` carries no reflectivity at
    all.  That is correct for a checkpoint (a pure diagnostic, recomputable)
    and wrong for every product whose output IS simulated reflectivity: each
    tile computes its own window and the transport, having no home for it,
    throws every one away.

    The rule itself is :func:`gpuwm.core.streaming.refl_inventory`, applied
    to this package's manifest, so the three kinds of object a sweep
    inventories -- the domain state, the store mapping and each tile buffer
    -- are each handled the way that route already handles them.  It reads
    ``existing_scratch`` and never allocates: :func:`gpuwm.core.streaming
    .prime_refl_10cm` is what creates the slot, and a slot that is genuinely
    absent stays absent so the refusal can still fire.

    The keys come back SORTED, which :func:`carrier_inventory`'s contract
    requires of everything in this package and which
    :func:`~gpuwm.core.streaming.refl_inventory`, appending to its base,
    does not do on its own.
    """
    live = _streaming.refl_inventory(carrier_inventory)(obj, names)
    return {key: live[key] for key in sorted(live)}


def is_checkpointed(key: str) -> bool:
    """Whether one carrier key belongs in a restart FILE as well as a store.

    THE CARRIER SET AND THE ARCHIVE'S MEMBER SET ARE NO LONGER THE SAME SET,
    and both streamed-checkpoint modules stated that they were -- correctly,
    until ``restart.CARRIED_SCRATCH_SLOTS`` gave cross-step state a way to
    say "and not in a file".  The difference is exactly that class: the two
    ``nwp_diagnostics`` tracker windows, two ``(ny, nx)`` planes, present only
    under ``nwp_diagnostics = 1``.  They are carriers because a tile buffer
    must not lose them between steps, and they are not checkpointed because a
    window means "max since that consumer last looked" and no file knows when
    the consumer will next look.

    So a checkpoint writer filters through this, a reader compares the file
    against the filtered set, and a restore ZEROES the rest -- which is what a
    resident restore does implicitly, because a resident state allocates them
    zeroed and ``restore_restart`` never writes them.
    """
    head, _, rest = key.partition("/")
    if head == 'diag':
        # The driver's checkpoint-only carriers (restart.
        # DRIVER_CHECKPOINT_ONLY_ATTRS: OLR, CLDFRA, the history_extension
        # stack with its AC* accumulations, ...) are in every resident
        # checkpoint under diag/<attr>; a streamed one writes them too, or a
        # resumed streamed run restarts the accumulations from zero.  Every
        # other diag/ member is a scattered output-only row, never saved.
        return is_absent_tolerant(key)
    if head == 'transport':
        from tilestream.sfire_smoke import OLD_MU_KEY
        from gpuwm.state_serialization_contract import CHEM_TIME_PREFIX
        if key == OLD_MU_KEY or key.startswith('transport/sfire_smoke/' + CHEM_TIME_PREFIX):
            return False
        raise ValueError('unknown transport operand cannot be silently dropped from a checkpoint')
    if head != "scratch":
        return True
    from gpuwm.io import restart

    # The held reflectivity volume rides in every checkpoint the store holds
    # it in (restart.HELD_OUTPUT_SCRATCH_SLOTS): the native NWP REFD_MAX
    # window reads it on the first step after a frame.
    return (restart.classify_scratch_slot(rest) == "serialize"
            or rest in restart.CHECKPOINTED_CARRIED_SCRATCH_SLOTS
            or rest in restart.HELD_OUTPUT_SCRATCH_SLOTS)


def is_absent_tolerant(key: str) -> bool:
    """A checkpointed member a restart file may lack or carry unasked.

    The streamed mirror of the resident reader's rule for
    ``restart.DRIVER_CHECKPOINT_ONLY_ATTRS`` (tolerant in both directions):
    a checkpoint written before the member existed restores the store's own
    value, and a member the store has no slot for is not restored.
    """
    head, _, rest = key.partition("/")
    if head == "scratch":
        # A checkpoint written before the held reflectivity was carried has
        # none; it resumes as it always did (restart.
        # held_reflectivity_absence_note says when that changes a frame).
        from gpuwm.io import restart

        return rest in restart.HELD_OUTPUT_SCRATCH_SLOTS
    if head != "diag":
        return False
    from gpuwm.io import restart

    return rest in restart.DRIVER_CHECKPOINT_ONLY_ATTRS


def checkpointed_carriers(arrays: Mapping) -> dict:
    """``arrays`` restricted to the members a restart archive may hold."""
    return {k: v for k, v in arrays.items() if is_checkpointed(k)}


def carried_only_carriers(arrays: Mapping) -> dict:
    """The complement of :func:`checkpointed_carriers`.

    A restore must ZERO these rather than leave whatever the store held: the
    resident semantics are "a restart starts them empty", and a store is
    restored IN PLACE, so leaving them alone would resume a window measured
    against a boundary from before the checkpoint.
    """
    return {k: v for k, v in arrays.items() if not is_checkpointed(k)}

#: Slots a STREAMED domain must carry that a RESTART must not save.
#:
#: :func:`carrier_manifest` is restart's manifest, and that is the right
#: single source of truth for everything a checkpoint holds.  It is NOT the
#: right answer for streaming, because the two questions differ:
#:
#:     restart asks "does this survive a file?"
#:     streaming asks "does this survive the gap between two steps?"
#:
#: The consumer-owned UH tracking windows (``gpuwm.core.uh_diag
#: .TRACKER_WINDOW_SLOTS``) answer NO to the first and YES to the second, and
#: ``gpuwm/io/restart.py:REBUILT_SCRATCH_SLOTS`` is explicit about why they
#: answer no: a window means "max since that consumer last looked", and a
#: checkpoint cannot know when the consumer will next look, so a restored
#: window would be measured against a boundary that no longer exists.  None of
#: that reasoning applies between two steps of one run.  ``dycore.step`` folds
#: this step's updraft helicity into them (uh_diag.device_fold_window) exactly
#: as it folds ``up_heli_max``, which IS a carrier -- the operator is the same
#: read-modify-write running max and the only difference is who zeroes it.
#:
#: MEASURED CONSEQUENCE of getting this wrong: with the windows excluded, a
#: streamed domain's ``uh_spawn_window`` stays the zero plane
#: ``DomainState.__init__`` allocated (state.py:720) for the whole run, each
#: tile buffer folds into its own tile-shaped copy and the next tile served by
#: that buffer overwrites it.  ``gpuwm.core.nest_spawn.SpawnWatch`` then reads
#: max 0.0 at every leg boundary, records ``no-signal``, and finally records
#: ``window-closed`` -- a sentence about the weather, for a trigger that was
#: blind.  ``tilestream/test_spawn_stream.py`` is that measurement, and its
#: negative control is this set removed again.
#:
#: The fold is horizontally local (a 9-point smooth plus the boundary copies
#: at WRF's own domain edges), so it tiles under the halo
#: ``harness.halo_radius`` prescribes exactly as every other carrier does; the
#: tile-local edge copies land in halo cells that are never scattered back,
#: except on a tile that really does own that domain edge.
#:
#: ONE NAME FOR ONE SET, again.  This is the same pair as
#: ``restart.CARRIED_SCRATCH_SLOTS`` and as
#: :data:`STREAMED_ONLY_SCRATCH_SLOTS` above -- three branches reached the
#: same conclusion by three routes -- so it is derived rather than restated,
#: for the reason the alias above gives.
STREAMING_ONLY_SLOTS: tuple[str, ...] = tuple(
    sorted(_restart_module().CARRIED_SCRATCH_SLOTS
           - _restart_module().CHECKPOINTED_CARRIED_SCRATCH_SLOTS))


def streaming_only_members(state=None) -> tuple[str, ...]:
    """The manifest keys a STREAMED domain carries and a CHECKPOINT drops.

    With ``state`` given, only the ones that state actually allocates --
    ``nwp_diagnostics = 0`` allocates none of them (state.py:707-720), which
    is why every lane in this project ran for months without noticing they
    were missing.
    """
    keys = tuple(f"scratch/{slot}" for slot in STREAMING_ONLY_SLOTS)
    if state is None:
        return keys
    # 2.9.1 (a9fe8de9f, follower windows through streamed lifecycle transport):
    # the carried scratch manifest, which names each declared follower's own
    # window (scratch/uh_follow_window.dNN); the fixed slot list does not.  The
    # exact-chain merge had taken the chain line's older body here.
    return tuple(sorted(_restart_module().carried_scratch_manifest(state)))


def streaming_manifest(state) -> dict[str, object]:
    """The inventory a STREAMED domain is attached with.

    Since feat-uh-accum, :func:`carrier_manifest` ALREADY carries these slots
    -- it takes ``restart.carried_scratch_manifest`` -- so this is that
    function under the name the spawn seam asks for, kept because
    :meth:`gpuwm.core.streaming.StreamedDomain.publish` and its gate name it
    and because the name says which of the two questions is being asked.
    """
    result = carrier_manifest(state)
    if getattr(state, 'chem', None) is not None:
        from tilestream.sfire_smoke import transport_fields
        result.update(transport_fields(state))
    return result


def streaming_inventory(obj, names=None) -> dict[str, object]:
    """:func:`carrier_inventory` over :func:`streaming_manifest`."""
    inner = getattr(obj, "arrays", None)
    if isinstance(inner, dict):
        obj = inner
    if isinstance(obj, Mapping):
        return carrier_inventory(obj, names)
    source = streaming_manifest(obj)
    keys = sorted(source) if names is None else list(names)
    return {key: source[key] for key in keys if source.get(key) is not None}


# Unlike a rank's permanent halo, a reused tile has a different owner on
# every visit. In particular thp0 (theta_m) and ww_pp (forced columns) are
# real inputs here, even though they can be left off a rank's seam.
_EOS_OUTPUTS = frozenset(("state/p", "state/al", "state/alt", "fields/p_hyd"))
_RADIATION_OUTPUTS = frozenset((
    "diag/cldfra", "diag/rthraten", "diag/olr",
    "driver/rthratenlw", "driver/rthratensw",
))
_UNUSED = frozenset(("fields/tke_pbl", "fields/smcrel"))
# 3-D fields overwritten every step and read ONLY by RRTMGP radiation (which
# runs before MYNN PBL and before NSSL2 microphysics) or checkpoints/history.
_MP_EFF_RADII = frozenset(("state/effc", "state/effi", "state/effs"))
_MYNN_RAD_CLOUD = frozenset(("fields/cldfra_bl", "fields/qc_bl", "fields/qi_bl"))
# 2-D fields neither read nor written by any active scheme under _standalone_mynn.
_STANDALONE_UNUSED_2D = frozenset((
    "fields/dz8w1", "fields/sfcprs", "fields/sfctmp",
    "fields/noahres", "fields/ebal", "fields/potevp", "fields/reslin",
    "fields/snotime", "fields/snopcx",
    "fields/fh", "fields/fm", "fields/rib",
    "fields/refd_max", "fields/sstsk",
    "fields/swnorm", "fields/qv1",
))
# Static 2-D fields never written under _standalone_mynn (excludes albbck/snoalb
# because RUC's DRIVER_TARGET_NAMES includes them).
_STANDALONE_STATIC_OUT = frozenset((
    "fields/isltyp", "fields/ivgtyp", "fields/lakemask", "fields/landmask",
    "fields/shdmax", "fields/shdmin", "fields/tmn", "fields/xland",
    "fields/embck", "fields/vegfra", "fields/sst", "fields/xice", "fields/xicem",
))
# Radiation 2-D outputs written only on radiation steps and never read on
# non-radiation steps under standalone MYNN/RUC (swint=0, slope_rad=0, urban=0).
_RAD_ONLY_2D_IO = frozenset((
    "fields/swddir", "fields/swddif", "fields/swddni", "fields/coszen",
))
# Radiation 2-D outputs read on non-radiation steps (by RUC or accumulators)
# but written ONLY on radiation steps.
_RAD_HELD_2D_OUT = frozenset((
    "fields/lwdnb", "fields/lwdnbc", "fields/lwdnt", "fields/lwdntc",
    "fields/lwupb", "fields/lwupbc", "fields/lwupt", "fields/lwuptc",
    "fields/swdnb", "fields/swdnbc", "fields/swdnt", "fields/swdntc",
    "fields/swupb", "fields/swupbc", "fields/swupt", "fields/swuptc",
    "fields/swdown", "fields/glw", "fields/gsw",
))
# Pure-output MYNN wrf_461 surface-layer fields (excludes the 7 INOUT fields:
# hfx, qfx, znt, qsfc, ust, mol, ustm) written unconditionally every step.
_MYNN_PURE_SURFACE_OUT = frozenset((
    "fields/br", "fields/cd", "fields/cda", "fields/ch", "fields/chs",
    "fields/chs2", "fields/ck", "fields/cka", "fields/cpm", "fields/cqs2",
    "fields/flhc", "fields/flqc", "fields/gz1oz0", "fields/lh",
    "fields/psih", "fields/psim", "fields/q2", "fields/qgh", "fields/qstar",
    "fields/regime", "fields/rmol", "fields/t2", "fields/th2",
    "fields/u10", "fields/v10", "fields/wspd", "fields/wstar", "fields/zol",
))
_MYNN_PBL_DIAG_2D = frozenset((
    "fields/kpbl", "fields/maxmf", "fields/maxwidth",
    "fields/ztop_plume", "fields/ktop_plume",
))
_RUC_DIAG_2D = frozenset((
    "fields/ruc_infiltr", "fields/ruc_smelt",
    "fields/ruc_runoff1", "fields/ruc_runoff2",
))
_RUC_SURFACE_PREP_2D = frozenset(("fields/psfc", "fields/sr"))
# HAILCAST stone-model arrays touched ONLY when hail.py's haildt cadence fires
# (default every 60 s = 50 steps at dt=1.2 s); unread and unwritten otherwise.
_HAILCAST_CADENCE_2D = frozenset((
    "scratch/hailcast_dhail1", "scratch/hailcast_dhail2",
    "scratch/hailcast_dhail3", "scratch/hailcast_dhail4",
    "scratch/hailcast_dhail5", "scratch/hailcast_diam_max",
    "scratch/hailcast_diam_mean", "scratch/hailcast_diam_std",
    "scratch/hailcast_runmax",
))


#: The acoustic loop's pressure velocity: every column anew before its first reader, but for the domain's outermost
#: ones, which the specified boundary leaves out and which the time mean of the mass flux reads.
ACOUSTIC_EDGE = frozenset(("acoustic/ww_pp",))


def edge_transfers(run=None) -> bool:
    """Opt in to reading just the specified boundary on audited single-card suites."""
    import os
    # A shared ring or a card-resident store has a different owner of the edge.
    return (os.environ.get("GPUWM_WINDOW_EDGE_FIELDS") == "1"
            and not getattr(run, "_outer_domain_step", False)
            and not getattr(run, "ranked", False)
            and getattr(run, "_card", None) is None)


def acoustic_edge(cfg) -> frozenset:
    """:data:`ACOUSTIC_EDGE` where nothing but the acoustic loop writes it, and nothing before the loop reads it."""
    return ACOUSTIC_EDGE if (
        getattr(cfg, "specified", False) and not any(getattr(cfg, key, 0) for key in (
            "nested", "open_x", "open_y", "periodic_x", "periodic_y", "cu_physics", "do_avgflx_em", "dfi_opt"))
    ) else frozenset()


def reflectivity_every_step(cfg) -> bool:
    """Whether every step makes the reflectivity anew: all of it but the specified ring, which keeps its words."""
    from gpuwm.core.nwp_diagnostics import hourly_reflectivity_due
    return cfg.mp_physics in (8, 18, 28) and hourly_reflectivity_due(cfg)


def _refreshes_radii(cfg):
    return (cfg.mp_physics == 18 or
            (cfg.mp_physics == 8 and getattr(cfg, "thompson_version", None) == "wrf_461"))


def _standalone_mynn(cfg):
    """The original non-NWP contract for storage, pricing and overlap."""
    return not getattr(cfg, "nwp_diagnostics", 0) and _mynn_ruc(cfg)


def _mynn_ruc(cfg):
    """Conditions shared by the ordinary and severe transfer inventories."""
    from gpuwm.core import regional_speed
    from gpuwm.wrf_exact import ENABLED
    return (not ENABLED and regional_speed.fast_defaults_active()
            and not regional_speed._adjoint_attached()
            and not storm_scale_fast.multirate_physics_requested()
            and cfg.mp_physics in (8, 18) and cfg.bl_pbl_physics == 5
            and cfg.sf_sfclay_physics == 5 and cfg.sf_surface_physics == 3
            and cfg.bl_mynn_version == "wrf_461"
            and cfg.wind_farm_scheme == "off"
            and cfg.ra_physics == 4 and cfg.ra_rrtmg_variant == "rte-rrtmgp"
            and cfg.ra_lw_physics == cfg.ra_sw_physics == -1
            and not any(getattr(cfg, key, 0) for key in (
                "cu_physics", "shcu_physics", "sf_ocean_physics", "nested",
                "ifire", "chem_sets", "pbl3d_opt", "swint_opt", "spp_pbl",
                "use_adaptive_time_step", "lightning_option",
                "afwa_diag_opt", "gsd_diagnostics", "diag_print",
                "solar_diagnostics", "sf_urban_physics", "sst_skin", "slope_rad",
                "mosaic_lu", "mosaic_soil", "sst_update", "tmn_update")))


def _shin_severe(cfg):
    """The NWP and UH layers requested together with the severe diagnostics."""
    return (getattr(cfg, "nwp_diagnostics", 0) == 1
            and getattr(cfg, "uh_layers", 0) == 1
            and getattr(cfg, "enable_severe_diagnostics", False))


# Assigned on every call. Keep the two lightning filter planes in the
# complete gather and scatter because advection reads adjacent cells.
_SEVERE_CURRENT = frozenset("scratch/" + name for name in (
    "sv_uh25", "sv_uh03", "sv_gust10", "sv_ltg_lpi", "sv_ltg_rate", "sv_hail_diam_2d",
))


# These read their own previous value only. The helicity and gust stencils
# act on the fresh model fields, never on a neighbouring window extreme.
# The two lightning filters and the HAILCAST updraft mask are NOT local.
_SHIN_WINDOW = frozenset("scratch/" + name for name in (
    "wspd10max", "w_up_max", "w_dn_max", "w_mean", "grpl_max", "refd_max",
    "hail_maxk1", "hail_max2d", "hail_maxk1_run", "hail_max2d_run",
    "up_heli_max", "up_heli_max01", "up_heli_max02", "up_heli_max03",
    "sv_uh25_min", "sv_uh03_min", "sv_uh02_min", "sv_max_gust10",
    "sv_ltg_max", "sv_ltg_jump", "sv_hail_diam_max", "sv_mslp_min", "sv_mslp_max",
))


def _standalone_shin(cfg):
    """Fast offline NSSL, Shin-Hong 4.8 and revised MM5 over four-layer Noah."""
    if (getattr(cfg, "bl_pbl_physics", None) != 11
            or getattr(cfg, "shinhong_version", None) not in ("wrf_481", "wrf_480")):
        return False
    from gpuwm.core import regional_speed
    from gpuwm.wrf_exact import ENABLED
    return (not ENABLED and regional_speed.fast_defaults_active()
            and not regional_speed._adjoint_attached()
            and not storm_scale_fast.multirate_physics_requested()
            and cfg.mp_physics == 18 and cfg.sf_sfclay_physics == 1
            and cfg.sf_surface_physics == 2 and cfg.num_soil_layers == 4
            and cfg.sf_surface_mosaic in (0, 1) and cfg.isfflx == 1
            and cfg.specified and cfg.bldt == 0.0 and cfg.physics_order == "wrf"
            and (not getattr(cfg, "nwp_diagnostics", 0) or _shin_severe(cfg))
            and cfg.wind_farm_scheme == "off"
            and cfg.ra_physics == 4 and cfg.ra_rrtmg_variant == "rte-rrtmgp"
            and cfg.ra_lw_physics == cfg.ra_sw_physics == -1
            and not any(getattr(cfg, key, 0) for key in (
                "cu_physics", "shcu_physics", "sf_ocean_physics", "nested",
                "ifire", "chem_sets", "pbl3d_opt", "swint_opt", "spp_pbl",
                "use_adaptive_time_step", "lightning_option",
                "afwa_diag_opt", "gsd_diagnostics", "diag_print",
                "solar_diagnostics", "sf_urban_physics", "sst_skin", "slope_rad",
                "mosaic_lu", "mosaic_soil", "sst_update", "tmn_update",
                "fractional_seaice", "shinhong_scu_mixing", "sf_surf_irr_scheme",
                "ua_phys", "kim_tofd", "grav_settling", "hmix_k_diag",
                "sf_lake_physics", "spp_lsm", "topo_shading", "surface_energy_diag")))


def _mynn_severe(cfg):
    """Fixed-clock standalone MYNN/RUC with all three severe consumers."""
    if not _shin_severe(cfg) or not _mynn_ruc(cfg):
        return False
    if (not cfg.specified or not cfg.moist or not cfg.use_theta_m or cfg.nz != 49
            or cfg.mynn_sfclay_variant != "wrf_461" or cfg.num_soil_layers != 9
            or cfg.bl_mynn_closure != 2.6 or cfg.bl_mynn_cloudpdf != 2
            or cfg.bl_mynn_mixlength != 1 or cfg.isfflx != 1
            or cfg.physics_order != "wrf" or cfg.bldt or cfg.km_opt != 4
            or cfg.diff_opt != 1 or any(getattr(cfg, key, 0) for key in (
                "bl_mynn_tkeadvect", "bl_mynn_mixscalars", "bl_mynn_output",
                "bl_mynn_mixaerosols", "bl_mynn_mixnumcon", "hmix_k_diag",
                "spp_lsm", "sf_surface_mosaic", "sst_update", "tslist",
                "do_avgflx_em", "mean_diag", "diurnal_diag", "output_diagnostics",
                "p_lev_diags", "z_lev_diags", "obs_nudge_opt", "madwrf_opt"))):
        return False
    if cfg.mp_physics == 8:
        return cfg.thompson_version == "wrf_461"
    from gpuwm.core.nssl2_contract import two_moment_hail_density_config
    return cfg.nssl_ccn_on == 0 and two_moment_hail_density_config(cfg)


def _standalone_transfers(cfg, *, severe=False):
    # Pricing a forcing cache and sharing a workspace have separate lifetimes.
    # Only the normal host sweep may opt into the severe MYNN transfer list.
    from gpuwm.core.sea_windows import without_updates
    cfg = without_updates(cfg)
    return (_standalone_mynn(cfg) or _standalone_shin(cfg)
            or (severe and _mynn_severe(cfg)))


# The Shin-Hong TKE that evolves is state/e_sgs. Both Registry diagnostics
# below remain in the store at their initial or restored bit patterns.
_SHIN_UNUSED = frozenset((
    "fields/tke_pbl", "fields/el_pbl", "fields/refd_max",
    "fields/sstsk", "fields/swnorm",
))
# Keep land categories and weights as inputs. Grid EMBCK is a mosaic
# average. Tile EMBCK is a parameter retained unchanged. Soil stacks,
# SMCREL, snow and even diagnostic land exports can carry on water or ice.
_NOAH_STATIC = frozenset((
    "fields/isltyp", "fields/ivgtyp", "fields/lakemask", "fields/landmask",
    "fields/shdmax", "fields/shdmin", "fields/tmn", "fields/xland",
    "fields/vegfra", "fields/sst", "fields/xice", "fields/xicem",
    "fields/snoalb", "fields/mavail", "fields/mosaic_cat_index",
    "fields/landusef2", "fields/embck_mosaic",
))
_NOAH_PREP = frozenset((
    "fields/psfc", "fields/sfcprs", "fields/sfctmp", "fields/qv1",
    "fields/dz8w1", "fields/rib", "fields/sr", "fields/chklowq",
))
_MM5_INOUT = frozenset(("znt", "ust", "ustm", "mol", "hfx", "qfx", "qsfc", "zol"))


def _shin_outputs():
    from gpuwm.core.physics_inventory import SFCLAY_OUTPUTS
    from tilestream.seam_carriers import PBL_EVERY_STEP
    return (PBL_EVERY_STEP | _NOAH_PREP
            | {"fields/kpbl", "fields/exch_h", "fields/exch_m"}
            | {"fields/" + key for key in SFCLAY_OUTPUTS if key not in _MM5_INOUT})


def _all_zero_words(store, keys):
    # Check the stored representation, including the sign of zero. Restarts
    # need not have retained the tile's aliased zero backing. Fall back for
    # the whole group on a missing or noncanonical component.
    from tilestream.host_rows import pitched
    arrays = [store.get(key) for key in keys]
    if any(a is None or getattr(a, "dtype", None) != np.float32
           or not (a.flags.c_contiguous or pitched(a)) for a in arrays):
        return False
    if all(isinstance(a, np.ndarray) for a in arrays):
        return all(not a.view(np.uint32).any() for a in arrays)
    if not all(hasattr(a, "__cuda_array_interface__") for a in arrays):
        return False
    import cupy as cp
    if not all(isinstance(a, cp.ndarray) for a in arrays):
        return False
    # A compact device store can have many views of the same zero
    # prefix. Test the longest at each address, then read one flag.
    prefixes = {}
    for a in arrays:
        ptr = a.data.ptr
        if ptr not in prefixes or a.size > prefixes[ptr].size:
            prefixes[ptr] = a
    return not bool(cp.stack([a.view(cp.uint32).any() for a in prefixes.values()]).any())


class StepInventory:
    """The full manifest plus directional copies during one normal step.

    The store always holds all carriers. No abbreviated manifest is
    exposed to restart, history, a direct TiledRun.sweep, or setup. The
    copy plan is keyed on the *selected* names, never on stale pointers.
    """

    def __init__(self, inventory):
        self.inventory = inventory
        self.interior_only = frozenset()
        #: Up: the domain's outermost cells only, everything else is written before it is read.
        self.edge_only = frozenset()
        self.zeros = None
        self.no_seaice_model = None
        self.inputs = self.outputs = frozenset()
        self.radiation_count = None
        self.rad_held_out = frozenset()

    def __call__(self, obj, names=None):
        return self.inventory(obj, names)

    def invalidate(self):
        self.zeros = None
        self.no_seaice_model = None

    @staticmethod
    def likely_skipped_keys(cfg) -> frozenset[str]:
        """Keys skipped on ordinary steps, for duplex group byte balancing."""
        from gpuwm.core.sea_windows import moved_by, without_updates
        if moved_by(cfg):
            return StepInventory.likely_skipped_keys(without_updates(cfg)) - moved_by(cfg)
        if _standalone_shin(cfg):
            from tilestream.seam_carriers import CUMULUS_TENDENCIES, SHARED_ZERO
            return (CUMULUS_TENDENCIES | SHARED_ZERO | _SHIN_UNUSED
                    | _shin_outputs() | _EOS_OUTPUTS | _MP_EFF_RADII
                    | _RADIATION_OUTPUTS | _RAD_ONLY_2D_IO
                    | (_SEVERE_CURRENT if _shin_severe(cfg) else {REFL_KEY}))
        severe = _mynn_severe(cfg)
        if not severe and not _standalone_mynn(cfg):
            return frozenset()
        from gpuwm.core.physics_inventory import MYNN_SURFACE_OUTPUTS
        from tilestream.seam_carriers import (
            CUMULUS_TENDENCIES, PBL_EVERY_STEP, SHARED_ZERO)
        skipped = (set(CUMULUS_TENDENCIES) | set(SHARED_ZERO) | set(_UNUSED)
                   | set(_STANDALONE_UNUSED_2D) | set(_STANDALONE_STATIC_OUT)
                   | set(_EOS_OUTPUTS) | set(_RADIATION_OUTPUTS)
                   | set(_RAD_ONLY_2D_IO) | set(_RAD_HELD_2D_OUT)
                   | (_SEVERE_CURRENT if severe else {REFL_KEY}) | set(PBL_EVERY_STEP)
                   | {"fields/exch_h", "fields/exch_m",
                      "fields/tsq", "fields/cov", "fields/sh3d",
                      "fields/sm3d", "fields/el_pbl", "fields/rainbl"}
                   | set(_MYNN_RAD_CLOUD) | set(_MYNN_PURE_SURFACE_OUT)
                   | set(_MYNN_PBL_DIAG_2D) | set(_RUC_DIAG_2D)
                   | set(_RUC_SURFACE_PREP_2D)
                   | {"fields/" + key + "_sea" for key in MYNN_SURFACE_OUTPUTS})
        if _refreshes_radii(cfg):
            skipped |= _MP_EFF_RADII
        if float(getattr(cfg, "haildt", 60.0) or 0.0) > 0.0:
            skipped |= _HAILCAST_CADENCE_2D
        return frozenset(skipped)

    @staticmethod
    def ordinary_moves(cfg):
        """``(never up, never down)`` between radiation steps and frames, for a plan's count of bytes; both empty for
        a suite whose steps send everything."""
        from gpuwm.core.sea_windows import moved_by, without_updates
        if moved_by(cfg):
            never_up, never_down = StepInventory.ordinary_moves(without_updates(cfg))
            return never_up - moved_by(cfg), never_down - moved_by(cfg)
        skipped = StepInventory.likely_skipped_keys(cfg)
        if not skipped:
            return frozenset(), frozenset()
        # Inputs that no step writes, and what only a radiation step writes, go up and never come back.
        inputs = _NOAH_STATIC if _standalone_shin(cfg) else _STANDALONE_STATIC_OUT
        return skipped - inputs - _RAD_HELD_2D_OUT, skipped | inputs | _RAD_HELD_2D_OUT | {
            "scratch/diff1_theta_initial", "driver/radiation_tendencies/rtheta"}

    @staticmethod
    def edge_keys(cfg) -> frozenset[str]:
        """Fields replaced on all but the specified domain boundary."""
        if not edge_transfers() or not _mynn_severe(cfg):
            return frozenset()
        return acoustic_edge(cfg) | ({REFL_KEY} if reflectivity_every_step(cfg) else frozenset())

    @contextmanager
    def sweep(self, run, cfg, control, scalars, *, refl_due=False,
              publish_ephemeral=True):
        if (run.pre_step_hook is not None
                or leased(run)
                or not _standalone_transfers(cfg, severe=True)
                or any(t.physics.eclipse is not None for t in run.tiles)):
            self.invalidate()
            yield
            return

        # A sea temperature update adds columns of its own to what a step moves, and changes nothing else in the lists.
        from gpuwm.core.sea_windows import moved_by, without_updates
        moved, cfg = moved_by(cfg), without_updates(cfg)
        from gpuwm.core.physics import (
            _physics_interval_steps, _radiation_step_due)
        from gpuwm.core.physics_inventory import (
            MYNN_SURFACE_OUTPUTS, physics_reuses_pbl_composition)
        from tilestream.seam_carriers import (
            CUMULUS_TENDENCIES, PBL_EVERY_STEP, SHARED_ZERO)

        if self.zeros is None:
            # One scan at first use and after in-place restart, never
            # per tile. NOTE: run.store drains the deferred seam, so NEVER
            # access run.store outside this one-time initialization block!
            store = run.store
            self.no_seaice_model = not any(
                str(k).startswith("fields/ice_") for k in store)
            z = set()
            held = CUMULUS_TENDENCIES | SHARED_ZERO
            if _all_zero_words(store, held):
                z.update(held)
            if ("fields/rainbl" in store
                    and _all_zero_words(store, ("fields/rainbl",))):
                z.add("fields/rainbl")
            if (self.no_seaice_model
                    and "fields/xice" in store
                    and "fields/xicem" in store
                    and _all_zero_words(store, ("fields/xice", "fields/xicem"))):
                z.update(("fields/xice", "fields/xicem"))
            self.zeros = frozenset(z) - moved

        shin = _standalone_shin(cfg)
        if shin:
            static_out = _NOAH_STATIC
            unused = _SHIN_UNUSED
            if cfg.sf_surface_mosaic:
                unused |= {"fields/ebal", "fields/reslin"}
            else:
                static_out |= {"fields/embck"}
        else:
            static_out = _STANDALONE_STATIC_OUT
            unused = _UNUSED | _STANDALONE_UNUSED_2D
        if not self.no_seaice_model:
            # Ice that melts through the land surface's threshold turns its
            # column into open water, land categories included.  Left out of
            # the scatter, the next window's gather brought the ice column's
            # categories back and the forecast in tiles was another one.
            from gpuwm.ocean.seaice import CROSSING_FIELDS
            static_out -= ({"fields/sst", "fields/xice", "fields/xicem"}
                           | {"fields/" + key for key in CROSSING_FIELDS})
        skip_in = self.zeros | unused | _EOS_OUTPUTS
        skip_out = self.zeros | unused | static_out | {"scratch/diff1_theta_initial"}
        ephemeral_out = set(_EOS_OUTPUTS)
        interior_only = frozenset()

        # HAILCAST stone-model arrays are untouched on non-haildt steps.
        if scalars is not None and "elapsed_seconds" in scalars:
            from gpuwm.core import hail as _hail
            if _hail.integrates(cfg):
                interval = float(getattr(cfg, "haildt", 60.0) or 0.0)
                if interval > 0.0:
                    _epoch = float(scalars.get(
                        "domain_start_offset",
                        getattr(run.tiles[0], "domain_start_offset", 0.0)) or 0.0)
                    _start = float(scalars["elapsed_seconds"]) - _epoch
                    _end = _start + float(cfg.dt)
                    if _start != 0.0 and int(_end / interval) <= int(_start / interval):
                        skip_in |= _HAILCAST_CADENCE_2D
                        skip_out |= _HAILCAST_CADENCE_2D

        if _shin_severe(cfg):
            # Both supported PBLs reduce the same local extrema. Only
            # window fields may discard their halos. The lightning filters
            # and the HAILCAST updraft mask still need neighbouring cells.
            # REFD_MAX samples level 0 on *every* diagnostic step, after
            # restoration of the specified-edge ring. That ring is all of
            # REFL_10CM a step still reads (edge_keys, MYNN). Current
            # diagnostics are complete replacements. Publish them at every
            # normal reader boundary.
            interior_only = _SHIN_WINDOW
            skip_in |= _SEVERE_CURRENT
            ephemeral_out.update(_SEVERE_CURRENT)
        elif not refl_due:
            skip_in |= {REFL_KEY}
            skip_out |= {REFL_KEY}

        edge_only = self.edge_keys(cfg) if edge_transfers(run) else frozenset()
        ephemeral_out.update(edge_only)

        # The buffer has not yet received the current domain clock during
        # prefetch. Use the override the driver WILL impose, not its stale
        # value on the previous occupant.
        values = dict(control.values) if control is not None else {}

        # Exact radiation cadence check (fail-closed to rad_due=True on any
        # override, forced refresh, missing clock, or dynamic solar modifier).
        rad_clean = all(
            getattr(t.physics, "swint", None) is None
            and getattr(t.physics, "topo_shortwave", None) is None
            and getattr(t.physics, "urban_coupler", None) is None
            for t in run.tiles)
        rad_due_now = True
        rad_due_next = True
        itimestep = None
        if (rad_clean and scalars is not None and "elapsed_seconds" in scalars
                and values.get("radiation_due_override") is None
                and not values.get("force_radiation_next_step", False)
                and not scalars.get("carriers_need_producer_refresh", False)
                and all(
                    getattr(t.physics, "radiation_due_override", None) is None
                    and not getattr(t.physics, "force_radiation_next_step", False)
                    and not getattr(t.physics, "carriers_need_producer_refresh", False)
                    for t in run.tiles)):
            carriers_state = scalars.get("carriers")
            unsourced = False
            if isinstance(carriers_state, dict):
                for cname in ("glw", "swdown", "gsw"):
                    row = carriers_state.get(cname)
                    if row is None or row.get("source") in (None, "unwritten"):
                        unsourced = True
                        break
            if not unsourced:
                now = float(scalars["elapsed_seconds"])
                epoch = float(scalars.get(
                    "domain_start_offset",
                    getattr(run.tiles[0], "domain_start_offset", 0.0)) or 0.0)
                itimestep = int(np.floor((now - epoch) / cfg.dt + 0.5)) + 1
                radt_minutes = float(run.tiles[0].physics.radt_minutes)
                stepra = _physics_interval_steps(radt_minutes, cfg.dt)
                rad_due_now = _radiation_step_due(
                    itimestep, stepra, radt_minutes, cfg.ra_call_offset)
                rad_due_next = _radiation_step_due(
                    itimestep + 1, stepra, radt_minutes, cfg.ra_call_offset)

        # NSSL2 and Thompson 4.6.1 overwrite state/effc, effi, effs every step
        # (preserving only the 1-cell spec_zone ring on specified domains).
        # Only RRTMGP radiation (before MP) and checkpoints/history read them.
        # Keep gather on pre-rad/publish steps so spec_zone ring restore is exact.
        if _refreshes_radii(cfg):
            if not rad_due_now and not rad_due_next and not publish_ephemeral:
                skip_in |= _MP_EFF_RADII
            if not rad_due_next:
                ephemeral_out.update(_MP_EFF_RADII)

        pbl_due = (
            physics_reuses_pbl_composition(cfg)
            and all(values.get("surface_pbl_due_override",
                               t.physics.surface_pbl_due_override) in (None, True)
                    for t in run.tiles))
        if pbl_due and shin:
            # The two suites share the same clock and publication rules,
            # but only MM5/Noah owns this set of unconditional writes.
            outputs = _shin_outputs()
            skip_in |= outputs
            ephemeral_out.update(outputs)
        elif pbl_due:
            # _run_mynn_pbl replaces its stack before composition. Exchange
            # coefficients are written in full by mynn_pbl_step.
            _pbl_ephem = (PBL_EVERY_STEP | {"fields/exch_h", "fields/exch_m"}
                          | _MYNN_PBL_DIAG_2D | _RUC_DIAG_2D | _RUC_SURFACE_PREP_2D)
            skip_in |= _pbl_ephem
            ephemeral_out.update(_pbl_ephem)
            # WRF 4.6.1 condenses using QSQ, then diagnoses fresh lengths,
            # stability functions and variances. The wrapper stages the old
            # arrays, but none of those five values reaches a CUDA input.
            if (cfg.bl_mynn_closure == 2.6 and cfg.bl_mynn_cloudpdf == 2
                    and cfg.bl_mynn_mixlength == 1 and not cfg.bl_mynn_tkeadvect):
                _mynn_diag = {"fields/tsq", "fields/cov", "fields/sh3d",
                              "fields/sm3d", "fields/el_pbl"}
                skip_in |= _mynn_diag
                ephemeral_out.update(_mynn_diag)
                # Warm wrf_461 skips staging cldfra_bl/qc_bl/qi_bl and rewrites
                # all three every step; only RRTMGP radiation reads them.
                pbl_calls = int((scalars or {}).get("call_counts", {}).get("ysu", 0))
                if pbl_calls > 0 and itimestep is not None and itimestep > 1:
                    if not rad_due_now:
                        skip_in |= _MYNN_RAD_CLOUD
                    if not rad_due_next:
                        ephemeral_out.update(_MYNN_RAD_CLOUD)
            if cfg.mynn_sfclay_variant == "wrf_461":
                skip_in |= _MYNN_PURE_SURFACE_OUT
                ephemeral_out.update(_MYNN_PURE_SURFACE_OUT)
                if all(t.physics.mynn_sfclay_sea_result is not None
                       for t in run.tiles):
                    # The ice wrapper seeds this second call from the ordinary
                    # surface outputs. tsk_sea is a separate input, keep it.
                    _sea_ephem = {"fields/" + key + "_sea" for key in MYNN_SURFACE_OUTPUTS}
                    skip_in |= _sea_ephem
                    ephemeral_out.update(_sea_ephem)

        # On ordinary non-output/non-checkpoint steps, no consumer reads
        # overwritten-every-step outputs from the store; output/checkpoint
        # steps pass publish_ephemeral=True to publish them bit-identically.
        if not publish_ephemeral:
            skip_out |= ephemeral_out

        # RRTMGP publishes these diagnostics but MYNN/RUC don't consume
        # them. Keep the coupled radiation rtheta as an INPUT every step.
        count = (scalars or {}).get("call_counts", {}).get("radiation")
        rad_held_out = frozenset()
        if count is not None:
            skip_in |= _RADIATION_OUTPUTS
            if rad_clean:
                skip_in |= _RAD_ONLY_2D_IO
                rad_held_out = _RAD_HELD_2D_OUT | _RAD_ONLY_2D_IO
        self.interior_only = interior_only
        self.edge_only = edge_only - moved
        self.inputs = skip_in - moved
        self.outputs = skip_out - moved
        self.radiation_count = count
        self.rad_held_out = rad_held_out
        try:
            yield
        finally:
            self.interior_only = self.edge_only = frozenset()
            self.inputs = self.outputs = frozenset()
            self.radiation_count = None
            self.rad_held_out = frozenset()

    def select_transfers(self, direction, tile, src, dst, stream):
        """Prune private transfer dictionaries, never the ring/store manifest."""
        skip = self.inputs if direction == "gather" else self.outputs
        if not skip:
            return
        if direction == "gather" and self.zeros:
            # Re-establish +0 on the copy-in stream before the normal
            # gather event. Several shapes are prefixes of the same buffer.
            import cupy as cp
            fills = {}
            for key in self.zeros:
                arr = dst.get(key)
                if arr is None:
                    continue
                ptr = arr.data.ptr
                fills[ptr] = max(fills.get(ptr, 0), arr.nbytes)
            for ptr, size in fills.items():
                cp.cuda.runtime.memsetAsync(ptr, 0, size, stream.ptr)
        if (direction == "scatter" and self.radiation_count is not None
                and tile.physics.call_counts["radiation"] == self.radiation_count):
            # Count actual calls, including forced refreshes. The canonical
            # store still has the previous words on held steps.
            skip |= (_RADIATION_OUTPUTS | {"driver/radiation_tendencies/rtheta"}
                     | self.rad_held_out)
        for key in skip:
            if key in src and key in dst:
                del src[key], dst[key]


def _scratch_slot(state, slot):
    return getattr(state, "_scratch", {}).get(slot)


def _carrier_reads(key):
    """The reads restart's manifest builders make for one key, as callables.

    The four homes in the module docstring, each read with the expression
    ``gpuwm/io/restart.py`` uses for that member family: ``state/<attr>``
    and ``acoustic/<attr>`` (state_manifest), ``scratch/<slot>`` (the
    scratch manifests), ``fields/<name>`` and ``driver/<tendencies>/<comp>``
    (_driver_manifest), ``driver/<attr>``, ``diag/<attr>`` and
    ``held/<attr>`` on the driver (``driver/pending_rainbl`` is the
    underscored ``_pending_rainbl``), and ``cumulus/<attr>`` on the cumulus
    callable.  Any other family yields nothing, so it is never located.
    """
    head, _, rest = key.partition("/")
    if not rest:
        return ()
    if key == "radiation/o33d_grid":
        # A tree's shared ozone field (streaming_manifest).  Unlocated, it kept every slab of every HRRR-suite nest
        # on the full walk each step: a tenth of a split 3-1 km nest's time.
        return (lambda s: getattr(s.physics, "o3rad", None),)
    parts = rest.split("/")
    if len(parts) == 1:
        name = parts[0]
        if head in ("state", "acoustic"):
            return (lambda s: getattr(s, name, None),)
        if head == "scratch":
            return (lambda s: _scratch_slot(s, name),)
        if head == "fields":
            return (lambda s: s.physics.fields.get(name),)
        if head in ("driver", "diag", "held"):
            hidden = "_" + name
            return (lambda s: getattr(s.physics, name, None),
                    lambda s: getattr(s.physics, hidden, None))
        if head == "cumulus":
            return (lambda s: getattr(s.physics.cumulus_callable, name, None),)
    elif len(parts) == 2 and head == "driver":
        group, component = parts
        return (lambda s: getattr(getattr(s.physics, group, None), component, None),)
    return ()


def carrier_locators(state, inventory) -> tuple[dict, list]:
    """``({key: read}, unlocated)`` for an inventory taken from ``state``.

    ``read(state)`` returns the array that key names NOW, without the walk.
    WHY: a split run refreshes every rank's inventory after each step,
    because the driver re-binds some carriers every step (the six
    ``driver/pbl_tendencies/*`` among them; see ``MultiGPUDomain.
    refresh_arrays``).  The walk that does it, :func:`streaming_inventory`,
    classifies every attribute and scratch slot again, which cost 1.5 to
    4.0 ms per rank per step on the 3 km cases, on the stepping thread, while
    a re-bind only ever replaces the array at the same place.

    A key is located only when one of :func:`_carrier_reads` returns the
    very object ``inventory`` holds for it.  A key no read reaches -- chem
    transport fields, output-only diagnostics, anything from a manifest
    family not listed there -- is returned in ``unlocated``, and the caller
    keeps the walk for that state.
    """
    located, unlocated = {}, []
    for key, value in inventory.items():
        for read in _carrier_reads(key):
            try:
                found = read(state)
            except (AttributeError, KeyError, TypeError):
                continue
            if found is value:
                located[key] = read
                break
        else:
            unlocated.append(key)
    return located, unlocated


#: Step counters a microphysics adapter keeps on the ``DomainState`` itself:
#: WRF's ITIMESTEP as the scheme was last called, ``None`` before its first
#: call.  ``gpuwm/io/restart.py`` files them as clock-derived, because a
#: resumed state has no counter and the adapter then starts from the model
#: clock.  A tile buffer is not resumed, it is REUSED: it keeps the counter
#: the previous tile left, so it needs the domain's before every tile.
#:
#: THE DEFECT.  P3's saturation adjustment at ``it <= 1``
#: (module_mp_p3.F:3348) ran in the first tile each buffer served in the
#: first step and in no other, so a ``[tiles]`` P3 run left the resident one
#: at step 1.  On a 3 km Plains storm case 10 m wind differed by up to
#: 4.5 m/s at 1 h.  The spectral bin scheme fills its bins from the
#: analysis at the same step and lost that fill in the same tiles.
SCHEME_STEP_COUNTERS: tuple[str, ...] = ("p3_itimestep", "fast_sbm_itimestep")


def carrier_scalars(state) -> dict[str, object]:
    """The non-array carriers -- exactly restart's JSON header fields.

    See the module docstring: ``elapsed_seconds`` is not bookkeeping, it is
    the argument to every physics cadence test.

    ``carriers`` is the surface-radiation carrier contract's serializable
    half (:meth:`gpuwm.core.radiation_carriers.CarrierContract.state`):
    per carrier, WHO wrote it and at what model second.  It rides with the
    clock because it fails exactly the way the clock fails: a tile buffer
    is BUILT at its own local t=0, so its contract says every producer
    last ran at model second ~0, and a fresh :class:`tilestream.driver.
    TiledRun` whose domain clock says hour N would feed the freshness law
    (``CarrierContract.check_before_consumption``) an age of N hours on
    its first surface step.  MEASURED: the 2.0 streamed real-case twin
    died at model second 3620 with "GLW ... last wrote it at model second
    0 ... tolerance 260 s" on the first step of its second wrfout frame,
    while the resident arm -- whose one driver keeps its stamps -- ran
    the full six hours bit-identical over the frames both produced.
    """
    out: dict[str, object] = {
        "elapsed_seconds": float(state.elapsed_seconds)}
    if hasattr(state, "_wrf_mass_carriers_cold"):
        out["wrf_mass_carriers_cold"] = bool(state._wrf_mass_carriers_cold)
    from gpuwm.wrf_exact import ENABLED as wrf_exact
    if wrf_exact:
        out["wrf_mass_carriers_ready"] = bool(getattr(
            state, "_wrf_mass_carriers_ready",
            state.existing_scratch("wrf_exact_muts") is not None))
        out["wrf_start_diagnostics_carried"] = bool(getattr(
            state, "_wrf_start_diagnostics_carried", False))


    if getattr(state, "_scratch", {}).get("ltng_ltngacttime") is not None:
        from gpuwm.core.lightning import host_clock
        clock = host_clock(state)
        out["lightning_clock"] = {"activation": clock["activation"],
                                  "calendar": list(clock["calendar"])}
    for name in ("_nwp_itimestep", "_history_window", "_interval_origin", "_native_nwp_prepared",
                 "_dfi_physics_epoch"):
        if hasattr(state, name):
            out[name] = getattr(state, name)
    for name in SCHEME_STEP_COUNTERS:
        if getattr(state, name, None) is not None:
            out[name] = int(getattr(state, name))
    driver = getattr(state, "physics", None)
    if driver is not None:
        from gpuwm.core.radiation_composition import radiation_adapters
        radiation={str(i):a.streaming_scalars() for i,a in enumerate(
            radiation_adapters(driver.radiation_callable))
            if callable(getattr(a,'streaming_scalars',None))}
        if radiation:out['radiation_owned']=radiation
        if wrf_exact and getattr(driver, "_wrf_rthraten", None) is not None:
            out["wrf_rthraten_coupled"] = bool(driver._wrf_rthraten_coupled)
        out["call_counts"] = dict(driver.call_counts)
        out["ysu_nan_guard_fires"] = int(driver.ysu_nan_guard_fires)
        out["microphysics_updates"] = int(driver.microphysics_updates)
        out["swdd_from_scheme"] = bool(getattr(driver, "_swdd_from_scheme", False))
        sea = getattr(driver, "surface_analysis", None)
        if sea is not None and sea.held_records():
            out["surface_analysis_held"] = sea.held_records()
        if storm_scale_fast.multirate_physics_requested():
            from gpuwm.core.multirate import pbl_checkpoint_payload
            cadence, _rates = pbl_checkpoint_payload(driver)
            if cadence is not None:
                out["multirate_pbl"] = cadence
        fire = getattr(driver, "fire", None)
        if fire is not None:
            from tilestream.sfire import clock_values
            out["fire_clocks"] = clock_values(fire)
            from tilestream.sfire import header_values
            out["fire_header"] = header_values(driver)
        contract = getattr(driver, "carriers", None)
        if contract is not None:
            out["carriers"] = contract.state()
            out["surface_radiation_policy"] = str(contract.policy)
            if getattr(driver, "carriers_need_producer_refresh", False):
                # The domain starts on radiation older than its last due
                # call (gpuwm.ingest.wrfrst._warm_start_driver_counters).
                # THE BREAKAGE THIS PREVENTS: a WRF restart on the adaptive
                # clock renewed those fluxes at its first step whole on the
                # card, and kept the old ones in tiles.
                out["carriers_need_producer_refresh"] = True
    return out


def carrier_row(row) -> dict[str, object]:
    """One record of the carrier contract as :meth:`gpuwm.core.radiation_carriers.CarrierContract.state` writes it.

    THE BREAKAGE THIS PREVENTS: tiles, ranks and their checkpoints copied the source and the time and left ``step_seconds``
    out, which an adaptive clock's record has. A run in tiles or on several cards that went on with half the step was then
    stopped for stale radiation, as one card was before that step was kept.
    """
    stamp, step = row["last_update_model_time"], row.get("step_seconds")
    return {"source": row["source"], "last_update_model_time": None if stamp is None else float(stamp),
            **({} if step is None else {"step_seconds": float(step)})}


def merge_carrier_records(driver, stored, *, elapsed=None) -> dict:
    """The DOMAIN's carrier records imposed on a buffer, produced-at kept
    monotone.

    The domain rows are AUTHORITATIVE for provenance: once the gather has
    filled a tile buffer with the domain's fields, the buffer's own local
    history (its builder's warmup radiation over synthetic fill) describes
    nothing, so each stored row's ``source`` always wins.  The produced-at
    stamp is the one thing merged rather than overwritten, in one narrow
    direction: when the buffer holds the SAME source with a STRICTLY NEWER
    numeric stamp that does not run ahead of the incoming clock, the
    buffer's stamp survives.  That is the CUDA-graph seam -- a captured
    step's Python stamped this buffer at the current model second, the
    domain dict was published a cadence earlier, and re-imposing the older
    stamp would erase a producer run that really happened.  The
    ``elapsed`` bound is what keeps a RESTART REWIND accurate: a buffer that
    integrated past the checkpoint holds stamps AHEAD of the restored
    clock, and a stamp from the discarded future must not survive into the
    resumed run (the freshness law refuses negative ages, so it would
    refuse the resume).

    Buffer-only rows (a carrier the stored dict does not mention) are kept
    as they are: dropping them would relabel a declared carrier
    ``unwritten`` and turn the next consumption into a refusal about a
    dict's completeness rather than about the sky.
    """
    contract = getattr(driver, "carriers", None)
    merged: dict = {} if contract is None else {
        name: carrier_row(row) for name, row in contract.state().items()}
    for name, row in stored.items():
        keep = carrier_row(row)
        mine = merged.get(name)
        if (mine is not None
                and mine["source"] == keep["source"]
                and isinstance(mine["last_update_model_time"], (int, float))
                and isinstance(keep["last_update_model_time"], (int, float))
                and mine["last_update_model_time"]
                > keep["last_update_model_time"]
                and (elapsed is None
                     or mine["last_update_model_time"] <= float(elapsed))):
            keep = mine                 # its stamp and the step it was made on
        merged[name] = keep
    return merged


def set_carrier_scalars(state, values) -> None:
    """Restore :func:`carrier_scalars` onto ``state``.

    A tiled loop must call this before every tile step, with the DOMAIN's
    clock -- not the buffer's.  ``dycore.step`` advances the buffer's clock
    once per call, so a buffer that serves k tiles per sweep would otherwise
    run k*dt ahead of the domain and evaluate the wrong due flags.

    The carrier contract is restored with the same call, through
    :func:`merge_carrier_records`, because a clock restored without its
    produced-at ledger is the streamed freshness defect: the buffer then
    holds hour-N fields under a contract that says every producer last ran
    at its own build time.  A ``values`` dict WITHOUT a ``carriers`` entry
    is a pre-contract artifact (a legacy streamed checkpoint header).
    ``carriers_need_producer_refresh`` (set by
    :func:`tilestream.checkpoint.restart_scalars` for such a header, and by
    :func:`carrier_scalars` for a domain whose driver asks for it) marks the
    driver to rerun its producers once before anything consumes them, one
    off-cadence radiation call.
    """
    state.elapsed_seconds = float(values["elapsed_seconds"])
    if "domain_start_offset" in values:
        # When the DOMAIN started, imposed with its clock by the model loop:
        # a buffer that counted its steps from the run's start took a late
        # nest's first step for one in the middle of every physics cadence.
        state.domain_start_offset = float(values["domain_start_offset"])
    if "wrf_mass_carriers_cold" in values:
        state._wrf_mass_carriers_cold = bool(values["wrf_mass_carriers_cold"])
    elif hasattr(state, "_wrf_mass_carriers_cold"):
        state._wrf_mass_carriers_cold = False
    if "wrf_mass_carriers_ready" in values:
        state._wrf_mass_carriers_ready = bool(values["wrf_mass_carriers_ready"])
        state._wrf_start_diagnostics_carried = bool(
            values.get("wrf_start_diagnostics_carried", False))


    incoming = values.get("lightning_clock")
    # An old restart has only array carriers. One resumed read rebuilds
    # the mirror; later sweeps carry it without any device scalar reads.
    if incoming is not None or getattr(state, "_lightning_host_clock", None) is not None:
        state._lightning_host_clock = (None if incoming is None else
            {"activation": incoming["activation"], "calendar": list(incoming["calendar"])})
    for name in ("_nwp_itimestep", "_history_window", "_interval_origin", "_native_nwp_prepared",
                 "_dfi_physics_epoch"):
        if name in values:
            setattr(state, name, values[name])
    for name in SCHEME_STEP_COUNTERS:
        # Absent means the domain has not called the scheme yet, or resumed
        # without a counter: the adapter starts from the clock, so the one
        # the buffer kept from its previous tile has to go.
        if name in values:
            setattr(state, name, int(values[name]))
        elif getattr(state, name, None) is not None:
            setattr(state, name, None)
    driver = getattr(state, "physics", None)
    if driver is not None and "wrf_rthraten_coupled" in values:
        driver._wrf_rthraten_coupled = bool(values["wrf_rthraten_coupled"])
    if driver is not None and "call_counts" in values:
        if 'radiation_owned' in values:
            from gpuwm.core.radiation_composition import radiation_adapters
            adapters=radiation_adapters(driver.radiation_callable)
            for index,payload in values['radiation_owned'].items():
                adapters[int(index)].streaming_restore_scalars(payload)
        driver.call_counts.clear()
        driver.call_counts.update(values["call_counts"])
        driver.ysu_nan_guard_fires = int(values["ysu_nan_guard_fires"])
        driver.microphysics_updates = int(values["microphysics_updates"])
        driver._swdd_from_scheme = bool(values.get("swdd_from_scheme", False))
        if values.get("surface_analysis_held") and getattr(driver, "surface_analysis", None) is not None:
            driver.surface_analysis.goes_on_with(values["surface_analysis_held"], state.elapsed_seconds)
        if storm_scale_fast.multirate_physics_requested():
            from gpuwm.core.multirate import set_pbl_cadence
            set_pbl_cadence(driver, values.get("multirate_pbl"))
        if "fire_clocks" in values:
            from tilestream.sfire import restore_clocks
            restore_clocks(driver.fire, values["fire_clocks"])
            if "fire_header" in values:
                import copy
                from tilestream.sfire import GRID_DIAGNOSTICS
                driver.fire._streamed_header = copy.deepcopy(values["fire_header"])
                record = values["fire_header"]["fire"]["grid"]
                for key in GRID_DIAGNOSTICS:
                    setattr(driver.fire.grid, key, tuple(record[key]) if key == "last_ignited_counts" else record[key])
        contract = getattr(driver, "carriers", None)
        stored = values.get("carriers")
        if contract is not None and stored is not None:
            policy = values.get("surface_radiation_policy")
            if policy is not None and str(policy) != str(contract.policy):
                from gpuwm.core.radiation_carriers import CarrierContractError

                raise CarrierContractError(
                    "the domain clock carries surface_radiation_policy = "
                    f"{policy!r} and this buffer's driver was built under "
                    f"{contract.policy!r}.  The policy binds into run "
                    "identity; a sweep that mixed the two would consume "
                    "unsourced carriers on some tiles and refuse them on "
                    "others.")
            contract.restore(merge_carrier_records(
                driver, stored, elapsed=values["elapsed_seconds"]))
        if contract is not None and values.get(
                "carriers_need_producer_refresh"):
            driver.carriers_need_producer_refresh = True


# --------------------------------------------------------------------------
# geography -- the audit's RANK 2, made checkable
# --------------------------------------------------------------------------

#: Driver attributes ``gpuwm/io/restart.py`` itself declares output-only
#: (``DRIVER_REBUILT_ATTRS``, with the reasoning inline at restart.py:590-615):
#: written by physics, never read back by it, refilled by the next due call.
#: They are NOT carriers -- and they are equally NOT gathered or scattered, so
#: under tiling each holds whatever the LAST tile through the buffer wrote.
#: Trajectory-inert, diagnostically wrong; :func:`geography_report` lists them
#: under ``output_only`` so that is a stated consequence rather than a
#: surprise.
OUTPUT_ONLY_DRIVER_ATTRS: tuple[str, ...] = (
    "olr", "cldfra", "hmix_k_diag", "sase_flux_diag", "last_sase_ledger",
    # The exact chain's RTHRATEN rows (restart.DRIVER_CHECKPOINT_ONLY_ATTRS):
    # the output-only total, and the strict coupled producer that exists
    # only under GPUWM_WRF_EXACT=1.  Swept so each tile's window reaches
    # the store and a checkpoint's diag/ member has a slot to restore into.
    "rthraten", "_wrf_rthraten",
)


def _uniform(array) -> bool:
    """True iff ``array`` is constant across its two horizontal axes."""
    import cupy as cp

    host = cp.asnumpy(array) if isinstance(array, cp.ndarray) else array
    host = np.asarray(host)
    if host.ndim < 2:
        return True
    flat = host.reshape(-1, host.shape[-2] * host.shape[-1])
    if flat.size == 0:
        return True
    return bool(np.all(flat == flat[:, :1]))


def geography_report(state, driver=None, *, max_depth: int = 4) -> dict:
    """Everything horizontally-shaped that a tile REBUILDS instead of gathering.

    The locality audit's rank-2 finding, turned into a measurement.  A tiled
    run constructs its tile ``DomainState`` (and its ``PhysicsDriver``) on
    ``tile_cfg``, so every array those constructors DERIVE rather than
    receive is computed from the TILE's extents.  For anything horizontally
    uniform that is exactly the parent's window and costs nothing.  For
    anything that varies it is wrong, and wrong in the specific way that a
    domain-centred test tile cannot see: ``projection.py:122-123`` puts the
    reference point at the domain centre, so the CENTRED tile reproduces the
    parent exactly (measured: 0.0000 deg error) while a corner tile is off by
    4.25 deg = 472 km, 10.9% in Coriolis.

    Returns ``{'setup': [...], 'driver': [...], 'output_only': [...],
    'scalars': {...}}``.  Each array record is
    ``(path, shape, dtype, uniform)``.  ``driver`` deliberately does NOT
    descend into ``driver.state`` (the ``DomainState`` back-reference): those
    arrays are covered by the carrier manifest and by ``setup``.
    ``cache_snapshots`` separately records owner-bound host cache inputs as
    ``(path, shape, dtype, nbytes)``; ``cache_snapshot_host_bytes`` counts
    distinct allocations at their actual dtype. These are pageable host
    arrays, not device VRAM or the pinned transport arena.
    """
    import cupy as cp

    from gpuwm.state_serialization_contract import STATE_SETUP_ARRAYS

    ny, nx = int(state.p.shape[-2]), int(state.p.shape[-1])
    horiz_shapes = {(ny, nx), (ny, nx + 1), (ny + 1, nx)}

    setup = []
    for name in STATE_SETUP_ARRAYS:
        value = getattr(state, name, None)
        if isinstance(value, (cp.ndarray, np.ndarray)) and value.ndim >= 2:
            setup.append((f"state.{name}", tuple(int(s) for s in value.shape),
                          str(value.dtype), _uniform(value)))

    driver_hits: list[tuple] = []
    output_only: list[tuple] = []
    cache_snapshots: list[tuple] = []
    snapshot_ids: set[int] = set()
    if driver is not None:
        carriers = {id(v) for v in carrier_manifest(state).values()}
        seen: set[int] = {id(state)}
        skip_names = set(OUTPUT_ONLY_DRIVER_ATTRS)

        def walk(obj, path, depth, sink):
            if depth > max_depth or id(obj) in seen:
                return
            seen.add(id(obj))
            if isinstance(obj, (cp.ndarray, np.ndarray)):
                shape = tuple(int(s) for s in obj.shape)
                if id(obj) not in carriers and shape[-2:] in horiz_shapes:
                    sink.append((path, shape, str(obj.dtype), _uniform(obj)))
                return
            if isinstance(obj, dict):
                for key, value in obj.items():
                    walk(value, f"{path}[{key!r}]", depth + 1, sink)
                return
            if isinstance(obj, (list, tuple)):
                for i, value in enumerate(obj):
                    walk(value, f"{path}[{i}]", depth + 1, sink)
                return
            members = getattr(obj, "__dict__", None)
            if members is None:
                return
            from gpuwm.core.geography_cache import geography_cache_snapshots
            for name, value in geography_cache_snapshots(obj).items():
                if id(value) not in snapshot_ids:
                    snapshot_ids.add(id(value))
                    cache_snapshots.append((f"{path}.{name}",
                                            tuple(value.shape), str(value.dtype),
                                            int(value.nbytes)))
            for key, value in list(members.items()):
                target = output_only if (depth == 0 and key in skip_names) \
                    else sink
                walk(value, f"{path}.{key}", depth + 1, target)

        walk(driver, "driver", 0, driver_hits)

    return {
        "setup": sorted(setup),
        "driver": sorted(driver_hits),
        "output_only": sorted(output_only),
        "cache_snapshots": sorted(cache_snapshots),
        "cache_snapshot_host_bytes": sum(rec[3] for rec in cache_snapshots),
        "scalars": {"has_msf": bool(getattr(state, "has_msf", False)),
                    "rotational": bool(getattr(state, "rotational", False))},
    }


def assert_tileable_geography(state, driver=None, *, allow=()) -> None:
    """Raise unless every rebuilt horizontal array is horizontally UNIFORM.

    This is the guard that keeps a silent 472 km position error out of a
    tiled run.  A tile whose setup is rebuilt is only equal to the parent's
    window when the parent's setup does not vary horizontally; the moment it
    does -- a real map projection, real terrain, real land use -- the tiled
    run and the monolithic run are integrating different problems, and the
    only tile that agrees is the one centred on the domain.

    Two failure classes, both raised here:

    ``VARIES`` arrays
        ``state.msft``/``f``/``ht`` (a real projection or terrain) or a
        scheme's own latitude/longitude grid (Dudhia, RRTMG, RRTMGP and
        Noah-MP each hold one on the SCHEME object, not on the state).  Fix
        by gathering them per tile, not by widening the halo -- no halo
        helps.

    ``has_msf`` / ``rotational``
        ``gpuwm/core/state.py:799-803`` derives both from domain-wide
        ``.any()`` reductions.  A tile whose window happens to be uniform
        flips the code path in ``moist.py:470-559`` and
        ``physics.py:1268``.  They are ``STATE_SETUP_SCALARS``: carry them
        from the parent, never recompute.  This refuses a state that has
        either set, because nothing in this pipeline carries them yet.

    ``allow`` is an iterable of paths to exempt, for a caller that has
    arranged to gather that array itself.
    """
    report = geography_report(state, driver)
    allow = set(allow)
    bad = [rec for rec in report["setup"] + report["driver"]
           if not rec[3] and rec[0] not in allow]
    scalars = report["scalars"]
    flags = [k for k, v in scalars.items() if v]
    if not bad and not flags:
        return
    lines = [f"    {path} {shape} {dtype}" for path, shape, dtype, _ in bad]
    raise GeographyNotTileable(
        "this configuration's geography is REBUILT per tile from the tile's "
        "own extents, and it varies horizontally, so every tile except the "
        "one centred on the domain would integrate a different problem "
        "(measured: 4.25 deg / 472 km / 10.9% in Coriolis at a corner tile, "
        "0.0000 at the centre -- a centred test tile CERTIFIES this bug).\n"
        + ("  horizontally varying:\n" + "\n".join(lines) + "\n" if lines else "")
        + (f"  domain-wide setup flags set: {flags} -- these are derived from "
           ".any() over the WHOLE domain (state.py:799-803) and a tile would "
           "recompute them from its window.\n" if flags else "")
        + "  Fix by GATHERING these per tile (they are horizontal windows "
          "like any other field), or restrict the tiled lane to uniform "
          "geography and say so.")


def carrier_bytes_per_cell(state, cfg) -> float:
    """Streamed bytes per MASS CELL, i.e. divided by ``nx*ny*nz``.

    The unit milestone one's numbers are quoted in (dry = 32.3 B/cell).
    """
    total = sum(int(a.nbytes) for a in carrier_manifest(state).values())
    return total / float(cfg.nx * cfg.ny * cfg.nz)


def snapshot_carriers(state) -> tuple[dict, dict]:
    """``(host copies of every carrier, the scalar carriers)``."""
    import cupy as cp
    arrays = {k: cp.asnumpy(v)
              for k, v in carrier_manifest(state).items()}
    return arrays, carrier_scalars(state)


def load_carriers(state, snapshot, *, scalars: bool = True) -> None:
    """Write a :func:`snapshot_carriers` back onto ``state``, in place.

    ``cupy``'s ``arr[...] = host_array`` routes through ``fill`` and raises
    ``non-scalar numpy.ndarray cannot be used for fill``, so the host side
    goes through ``ndarray.set`` instead of an ellipsis assignment.
    """
    import cupy as cp

    arrays, scal = snapshot
    manifest = carrier_manifest(state)
    if set(manifest) != set(arrays):
        raise CarrierIncompleteError(
            "carrier key sets differ: "
            f"{sorted(set(manifest) ^ set(arrays))} -- take the manifest "
            "from a state that has already run one step (w0avg and friends "
            "are allocated lazily)")
    for key, value in arrays.items():
        target = manifest[key]
        if isinstance(value, cp.ndarray):
            cp.copyto(target, value)
        else:
            target.set(np.ascontiguousarray(value))
    if scalars:
        set_carrier_scalars(state, scal)


def field_digests(manifest) -> dict[str, str]:
    """Per-carrier SHA-256, for localizing a failure."""
    import hashlib

    import cupy as cp

    out = {}
    for key, arr in manifest.items():
        host = np.ascontiguousarray(cp.asnumpy(arr))
        digest = hashlib.sha256()
        digest.update(key.encode("utf-8"))
        digest.update(host.dtype.str.encode("ascii"))
        digest.update(np.asarray(host.shape, dtype=np.int64).tobytes())
        digest.update(host.tobytes(order="C"))
        out[key] = digest.hexdigest()
    return out


def unsupported_shapes(manifest, nz: int, ny: int, nx: int,
                       *, layers_ok: bool = True) -> dict[str, tuple]:
    """``{key: shape}`` for carriers ``tilestream.gather`` cannot classify.

    Now EMPTY for every configuration measured, and the two-line change that
    made it so is worth recording.  The soil layers (``fields/smois``,
    ``tslb``, ``sh2o``, ``smcrel`` -- leading extent 4), Noah-MP's snow
    layers (``snicexy``, ``snliqxy``, ``tsnoxy`` -- 3) and its combined
    snow-soil coordinate (``zsnsoxy`` -- 7) have a leading axis that is
    neither ``nz`` nor ``nz+1``.  They are ordinary horizontal windows -- the
    transport carries the leading axis through as the copy's ``depth``, so
    the block copy is byte-for-byte a mass field's -- and
    ``gather.classify(..., layers_ok=True)`` now says so.

    The genuinely dangerous half was ``gather.domain_extents``, which
    inferred ``nz = min(leading extents) = 3`` for a 49-level domain and did
    not raise.  It now raises unless the caller passes ``nz``, which is why
    every physics entry point threads ``nz=cfg.nz`` through.

    Pass ``layers_ok=False`` to see the pre-fix answer.
    """
    from tilestream import gather as _gather

    bad = {}
    for key, arr in manifest.items():
        try:
            _gather.classify(arr.shape, nz, ny, nx, layers_ok=layers_ok)
        except Exception:                       # noqa: BLE001 -- SpecError
            bad[key] = tuple(int(s) for s in arr.shape)
    return bad


# --------------------------------------------------------------------------
# building a physics-on probe state
# --------------------------------------------------------------------------

def default_builder(cfg, seed: int = 20_260_731, *,
                    start_time=None, latitude_deg: float = 35.0,
                    longitude_deg: float = -97.5, shared=None, physics=None, prepare=None, terrain=None):
    """``(state, driver)`` -- a seeded moist state with physics attached.

    ``harness.make_state`` cannot serve here for two reasons and both are
    physical, not incidental:

    * it attaches no ``PhysicsDriver``, and ``dycore.step`` raises without
      one as soon as ``physics_enabled(cfg)``;
    * its base state is a constant 300 K potential temperature, which at a
      20 km model top puts the model-top TEMPERATURE at 102 K.  RRTMGP
      refuses that outright (its k-distribution is valid over [160, 355] K).
      This builds on the WK82 analytic sounding instead -- 217 to 299 K over
      the same column -- and seeds ``qv``/``qc`` from it so the moist
      schemes exercise their real branches rather than their null ones.

    The sounding is a function of z ALONE and latitude/longitude are
    horizontally uniform, so every setup array stays horizontally uniform
    and milestone one's "a tile's setup equals the parent's window"
    argument is untouched.  A REAL forecast breaks that -- land use, soil
    type, vegetation fraction, albedo and lat/lon all vary horizontally --
    and those arrays then need gathering exactly like terrain.  Most of them
    are already in the carrier manifest (``fields/*``) and so are streamed
    anyway; the exceptions are the radiation and Noah-MP lat/lon grids
    (0.33 B/cell together) and the ozone climatology (1-D in p).

    ``shared`` is a :class:`tilestream.shared_workspace.SharedTileWorkspaces`
    for this state to DRAW its scratch arena, rebuilt-symbol storage and
    RRTMGP chunk workspace from instead of allocating its own.  It has to be
    supplied here rather than attached to the finished state, because
    ``DomainState.scratch`` caches the first buffer it hands out per slot and
    the ``update_diagnostics`` call below has already claimed several by the
    time this function returns.  Measured worth at 128x128x49
    full+MYNN+Noah-MP: 907.2 MiB of arena plus 89.6 MiB of rebuilt symbols
    that a second buffer no longer pays.
    """
    from datetime import datetime, timezone

    import cupy as cp

    from gpuwm.core.diagnostics import update_diagnostics
    from gpuwm.core.grid import make_base_state, make_vertical_coord
    from gpuwm.core.physics import initialize_physics, physics_driver_required
    from gpuwm.core.state import DomainState, init_at_rest
    from gpuwm.verify.cases.wk82 import wk82_sounding

    from tilestream import shared_workspace as _shared

    from tilestream import harness as _harness

    # ``physics`` replaces arguments of ``initialize_physics``; ``prepare`` is
    # given the state before the physics is attached to it; ``terrain`` (m)
    # replaces the flat ground.
    coord = make_vertical_coord(cfg.nz, hybrid_opt=cfg.hybrid_opt,
                                etac=cfg.etac)
    base = make_base_state(coord, lambda z: wk82_sounding(z)[0],
                           p_surf=cfg.p_surf, ztop=cfg.ztop, terrain_z=terrain)
    if shared is None:
        state = init_at_rest(cfg, coord, base)
    else:
        # init_at_rest's body, with the two shared allocations injected at
        # construction.  DomainState takes both as constructor arguments and
        # init_at_rest does not forward them, so this is the seam; nothing
        # else about the state differs, and the gate compares the two paths.
        state = DomainState(cfg, scratch_arena=shared.arena,
                            dycore_state_workspace=shared.dycore)
        state.load_base(coord, base)
    rng = np.random.default_rng(seed)

    def fill(name, amp, xdup, ydup):
        arr = getattr(state, name)
        vals = amp * rng.standard_normal(arr.shape)
        if xdup:
            vals[..., -1] = vals[..., 0]
        if ydup:
            vals[:, -1, :] = vals[:, 0, :]
        arr[...] = cp.asarray(vals, dtype=arr.dtype)

    for name, amp, xdup, ydup in _harness._SEED_FIELDS:
        fill(name, amp, xdup, ydup)
    state.w[0] = 0.0
    state.w[-1] = 0.0
    update_diagnostics(state)
    for name, amp, xdup, ydup in _harness._SEED_TENDENCIES:
        fill(name, amp, xdup, ydup)
    for name, amp, xdup, ydup in _harness._SEED_ACOUSTIC:
        fill(name, amp, xdup, ydup)
        if name == "ph_pp":
            state.ph_pp[0] = 0.0

    if getattr(state, "qv", None) is not None:
        z = np.asarray(state.height_half(), dtype=np.float64)
        qv_col = wk82_sounding(z)[1]
        if qv_col.ndim == 1:
            z, qv_col = z[:, None, None], qv_col[:, None, None]
        state.qv[...] = cp.asarray(
            np.maximum(qv_col
                       * (1.0 + 0.20 * rng.standard_normal(state.qv.shape)),
                       1e-9), dtype=state.qv.dtype)
        if getattr(state, "qc", None) is not None:
            blob = 4.0e-4 * np.exp(-((z - 4000.0) / 2500.0) ** 2)
            state.qc[...] = cp.asarray(
                np.maximum(blob
                           * (1.0 + 0.3 * rng.standard_normal(
                               state.qc.shape)), 0.0),
                dtype=state.qc.dtype)
        update_diagnostics(state)

    if prepare is not None:
        prepare(state)
    if not physics_driver_required(cfg):
        return state, None
    if start_time is None:
        start_time = datetime(2011, 4, 27, 18, 0, 0, tzinfo=timezone.utc)
    lat = np.full((cfg.ny, cfg.nx), float(latitude_deg), dtype=np.float64)
    lon = np.full((cfg.ny, cfg.nx), float(longitude_deg), dtype=np.float64)
    from gpuwm.hydro.windows import made_up
    with made_up():
        driver = initialize_physics(state, cfg, **{
            "radiation_start_time": start_time,
            "radiation_latitude": lat, "radiation_longitude": lon,
            "noahmp_start_time": start_time,
            "noahmp_latitude": lat, "noahmp_longitude": lon,
            **_harness.declared_carrier_kwargs(cfg), **(physics or {})})
    _harness.declare_offline_gsw(driver, cfg)
    # The radiation adapter is only reachable once the driver exists, so the
    # RRTMGP half of the sharing is attached here rather than above.
    _shared.attach(state, shared)
    return state, driver


# --------------------------------------------------------------------------
# the two proofs
# --------------------------------------------------------------------------

def assert_carrier_inventory_complete(cfg, *, streamed=None, nsteps: int = 8,
                                      warmup: int = 1, seed_a: int = 11,
                                      seed_b: int = 22, builder=None,
                                      stream_scalars: bool = True) -> None:
    """Raise unless ``streamed`` is the ENTIRE cross-step state of ``cfg``.

    Same operational shape as
    :func:`tilestream.driver.assert_streaming_inventory_complete` -- dirty a
    state by stepping it, overwrite only the candidate streamed set with a
    different state's data, step again, demand bit-identical results -- with
    the two changes that make it see physics:

    * the comparison scope is the WHOLE :func:`carrier_manifest`, not
      STATE_SERIALIZED_ATTRS, so scratch accumulators and driver arrays are
      no longer invisible;
    * the probe states are built with a ``PhysicsDriver`` attached.

    ``streamed=None`` (the default) tests the whole manifest -- the claim
    this module makes.  Pass a subset to test a smaller candidate; every
    subset tried so far fails, which is the point.

    ``nsteps`` defaults to 8, not 2, on this project's own precedent: the
    minimum halo was certified wrong twice by tests at N<=3.  A shorter run
    can accidentally pass -- at ``radt=12 min, cudt=5 min, bldt=0`` a 2-step
    run passes with the scalar carriers dropped, purely because no cadence
    boundary falls inside it.
    """
    import cupy as cp

    from tilestream import harness as _harness

    build = builder or default_builder

    fresh, _ = build(cfg, seed_b)
    _harness.run_steps(fresh, cfg, warmup)
    source = {k: v.copy() for k, v in carrier_manifest(fresh).items()}
    source_scalars = carrier_scalars(fresh)

    dirty, _ = build(cfg, seed_a)
    _harness.run_steps(dirty, cfg, warmup + nsteps)

    target = carrier_manifest(dirty)
    if set(target) != set(source):
        raise CarrierIncompleteError(
            "the two probe states disagree on their carrier manifest: "
            f"{sorted(set(target) ^ set(source))}")

    keys = sorted(source) if streamed is None else sorted(streamed)
    missing = [k for k in keys if k not in target]
    if missing:
        raise CarrierIncompleteError(f"streamed keys not on the state: {missing}")
    for key in keys:
        target[key][...] = source[key]
    if stream_scalars:
        set_carrier_scalars(dirty, source_scalars)

    _harness.run_steps(dirty, cfg, nsteps)
    _harness.run_steps(fresh, cfg, nsteps)
    cp.cuda.runtime.deviceSynchronize()

    got = field_digests(carrier_manifest(dirty))
    want = field_digests(carrier_manifest(fresh))
    differing = sorted(k for k in want if got.get(k) != want[k])
    if differing:
        raise CarrierIncompleteError(
            f"the candidate streaming set ({len(keys)} of {len(want)} "
            "carriers) is NOT the whole cross-step state: after overwriting "
            f"only it on a dirtied state, {len(differing)} carriers still "
            f"differ from a freshly built run, starting with "
            f"{differing[:8]}.  A tiled run reusing one tile buffer cannot "
            "reproduce a monolithic one until those are streamed too.")


def assert_buffer_reuse_clean(cfg, *, nsteps: int = 4, builder=None,
                              order=("A", "B", "A", "B", "B", "A"),
                              stream_scalars: bool = True) -> None:
    """Raise if pushing two different tiles through ONE buffer leaks.

    :func:`assert_carrier_inventory_complete` compares two SEPARATE states,
    so it cannot see state that is SHARED rather than carried -- a module
    global, an ``lru_cache``, a closure, or an array a scheme adapter hangs
    off itself.  That state would be identical in both probe states and
    cancel out of the comparison, while in a tiled run it would be one
    object serving every tile.

    This is the test that sees it.  One ``DomainState``, one
    ``PhysicsDriver``, one scratch arena, one process; two independently
    seeded tiles A and B pushed through it in both orders; each result
    compared against the same tile run on a buffer that never saw the other.
    If any bit of A survives ``load_carriers`` and changes B's answer, this
    raises.

    MEASURED CLEAN at every rung up to full physics + MYNN + Noah-MP (229
    carriers, six passes, both orders).  The negative control -- the same
    test with ``stream_scalars=False`` -- LEAKS in 89 to 93 carriers, which
    is what gives the positive result its teeth.
    """
    import cupy as cp

    from tilestream import harness as _harness

    build = builder or default_builder

    snaps = {}
    for name, seed in (("A", 101), ("B", 202)):
        state, _ = build(cfg, seed)
        _harness.run_steps(state, cfg, 1)         # allocate lazy carriers
        snaps[name] = snapshot_carriers(state)
        del state
        cp.get_default_memory_pool().free_all_blocks()

    reference = {}
    for name, snap in snaps.items():
        buf, _ = build(cfg, 999)
        _harness.run_steps(buf, cfg, 1)
        load_carriers(buf, snap, scalars=stream_scalars)
        _harness.run_steps(buf, cfg, nsteps)
        reference[name] = field_digests(carrier_manifest(buf))
        del buf
        cp.get_default_memory_pool().free_all_blocks()

    buf, _ = build(cfg, 999)
    _harness.run_steps(buf, cfg, 1)
    failures = []
    for index, name in enumerate(order):
        load_carriers(buf, snaps[name], scalars=stream_scalars)
        _harness.run_steps(buf, cfg, nsteps)
        got = field_digests(carrier_manifest(buf))
        want = reference[name]
        differing = sorted(k for k in want if want[k] != got.get(k))
        if differing:
            failures.append((index, name, differing))
    cp.cuda.runtime.deviceSynchronize()
    if failures:
        index, name, differing = failures[0]
        raise CarrierIncompleteError(
            f"tile {name} at position {index} of {list(order)} did not "
            f"reproduce its own solo run: {len(differing)} carriers differ, "
            f"starting with {differing[:8]}.  Something outside the streamed "
            "set is SHARED between tiles rather than carried by them, and "
            f"{len(failures)} of {len(order)} passes are affected.")
