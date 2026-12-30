"""Measured ordinary-member concurrency, below the live memory ceiling."""
from __future__ import annotations

from dataclasses import dataclass

from gpuwm.ensemble.packing import MemberBatch, MemberPackingPlan


# Selected from the regional throughput sweep documented in
# docs/dev/ensemble-packing-benchmark.md. This bounds ordinary models and
# component cohorts; qualified native member batches keep their own policy.
DEFAULT_ORDINARY_MEMBER_CAP = 2
#: Under the interpreter lock (the sweep above) two members at once were the most that paid. On free-threaded
#: CPython 3.14t, the installer's interpreter, the default physics measured faster with every member the card held.
FREE_THREADED_MEASUREMENT = (
    "21 Dec 2026, one RTX PRO 6000 Blackwell card held still (b4timed), the 300 x 240 3 km Vienna start of 21 Dec 00 UTC on "
    "thompson-mp28-mynn-gsd41-mynn-ruc-rrtmg-legacy-v1 with the adaptive clock, 1800 model seconds: one member "
    "18.0 s and 24.5 s of forecast (first and last arm), two at once 22.3 s each, four at once 32.1 s each")
POLICY = "gpuwm-ordinary-member-packing-policy-v1"


def ordinary_member_policy(request, *, concurrent):
    """Resolve an explicit cap or the default without changing the request.

    Admission still prices the complete selected physics on each sampled
    card. A small card can execute fewer members, including a streamed
    member. Sequential checkpoint/radar/binding routes keep their policy.
    """
    explicit = request.max_ordinary_members_per_device
    selected = explicit
    source = "explicit_request" if explicit is not None else "existing_memory_admission"
    if explicit is None and concurrent and request.members > 1 and request.recipe != "wofs":
        from gpuwm.free_threading import gil_enabled
        if gil_enabled():
            selected = DEFAULT_ORDINARY_MEMBER_CAP
            source = "measured_default"
        else:
            # On free-threaded Python the members' host threads run at once, so members past two still add
            # speed: the card's free memory decides (FREE_THREADED_MEASUREMENT).
            source = "live_memory_admission_free_threaded"
    elif explicit is None and concurrent and request.recipe == "wofs":
        source = "live_memory_admission"
    return selected, {"schema": POLICY, "source": source,
        "max_ordinary_members_per_device": selected,
        "physical_memory_ceiling": "unchanged_per_card_admission",
        "numerics": "original_member_physics_and_clocks"}


# How many ordinary members one card holds at once, priced as the members they are.
#
# THE BREAKAGE THIS PREVENTS (22 Dec 2026): ten members of a 406 x 270 x 49 3 km ensemble ran in four waves on one
# card (three at a time), so no map of the whole roster could be drawn before the last wave, 25 minutes after the
# members started.  Two things stood in the way:
#
# * :func:`gpuwm.ensemble.packing.pack_members` charges every member a whole process: the dearest variant's envelope,
#   with its own CUDA context, kernels and allocator margin and the ensemble's product buffers.  Members of one wave are
#   threads of one process and share all of those.  At this shape a member was charged 15.9 GB and held 10.2 to 10.7 GB
#   (8.6 to 9.2 GB for the YSU variants);
# * MYNN's workspace was sized by the card (98,304 columns) and not by the calls: 109,620 columns walk as two calls of
#   54,810 at either width (:func:`gpuwm.core.mynn_pbl_scratch.mynn_column_pieces`), so 1.9 GB of every member's
#   workspace was never written.
#
# THE PRICE OF A COHORT is what one process pays once (context, kernels, the unmodelled residue and the ensemble's
# product buffers, each at the size the whole-forecast envelope already carries), plus each member's own itemized
# arrays, plus ONE allocator margin, the largest of the cohort.  One margin is enough because cached blocks are common
# property: an allocation that finds no room takes the blocks the other members' pools hold unused before it fails
# (:mod:`gpuwm.ensemble.member_stream`).
#
# THE WIDTH is the widest whole number of equal calls whose cohort fits, never narrower than
# :data:`NARROWEST_COHORT_WIDTH`: the width changes speed, never a byte of output.
#
# THE WAVES are the fewest that fit, and equal: ten members that do not fit together run as five and five, not as six
# and four or three, three, three and one, because the last member of a short wave runs alone and slowly.
#
# HOST MEMORY is not priced: a member holds under 4 GB of it beside 8 to 9 GB of the card (406 x 270 x 49: 33.5 GB for
# the process with three members, 44.5 GB with six), so the card is full first.
#
# Every member is still its own model with its own clock, stream and pool.  Nothing here changes a forecast; a cohort
# that would need more waves than :func:`pack_members` gives keeps that packing.

SCHEMA = "gpuwm-ordinary-member-cohort.v1"
#: The narrowest MYNN width a cohort is packed at.  Upstream sweep of one call on 82,944 columns (RTX 5090,
#: 30 Sep 2026): 14.45 ms at 41,472, 16.38 at 32,768, 19.26 at 24,576, 23.12 at 16,384 and 36.59 at 8,192.  Below
#: 16,384 the call's own cost grows faster than one more member at once gives back.
NARROWEST_COHORT_WIDTH = 16_384


@dataclass(frozen=True)
class MemberPrice:
    """One member's own device bytes at one MYNN width."""
    itemized_bytes: int
    margin_bytes: int
    #: What one process pays once, however many members it runs.
    shared_bytes: int


def member_price(estimate) -> MemberPrice:
    """Split one member's whole-forecast envelope into its own arrays, its allocator margin and the shared part.

    ``estimate`` is :class:`gpuwm.core.preflight.ExperimentMemoryEstimate`; the three parts add up to its
    ``peak_envelope_bytes``.  A nest's residue belongs to the member that runs the nest.
    """
    from gpuwm.core.preflight import ENVELOPE_UNMODELLED_BYTES
    itemized = int(estimate.subtotal_bytes)
    pooled = int(estimate.alloc_estimate_bytes)
    shared = int(estimate.envelope_intercept_bytes) + ENVELOPE_UNMODELLED_BYTES
    nests = int(estimate.peak_envelope_bytes) - pooled - shared
    if nests < 0 or pooled < itemized:
        raise ValueError("a member's envelope is smaller than its named parts")
    return MemberPrice(itemized + nests, pooled - itemized, shared)


def cohort_bytes(prices, *, once_bytes=0, each_bytes=0) -> int:
    """Device bytes the named members need at the same time on one card."""
    prices = tuple(prices)
    if not prices:
        return 0
    return (int(once_bytes) + max(price.shared_bytes for price in prices)
            + sum(price.itemized_bytes for price in prices) + int(each_bytes) * len(prices)
            + max(price.margin_bytes for price in prices))


def equal_groups(members: int, groups: int) -> tuple[int, ...]:
    """``members`` in ``groups`` sizes that differ by at most one, the larger first."""
    size, more = divmod(int(members), int(groups))
    return tuple(size + 1 for _ in range(more)) + tuple(size for _ in range(int(groups) - more))


def width_candidates(columns, own_width: int, *, narrowest: int = NARROWEST_COHORT_WIDTH) -> tuple[int, ...]:
    """MYNN widths to try, widest first: the calls the run's own width makes, then one more call at a time.

    ``columns`` holds the column count of every MYNN domain.  The first candidate is the widest call those domains
    make at ``own_width``, so it launches exactly what the run would have launched.
    """
    from gpuwm.core.mynn_pbl_scratch import mynn_column_pieces
    columns = tuple(int(count) for count in columns)
    if not columns:
        return ()
    width = max(mynn_column_pieces(count, own_width) for count in columns)
    found = [width]
    largest = max(columns)
    calls = -(-largest // width)
    while True:
        calls += 1
        width = -(-largest // calls)
        if width < int(narrowest):
            return tuple(found)
        found.append(max(mynn_column_pieces(count, width) for count in columns))


def pack_cohorts(members: int, cards, price, *, cap=None, reason=""):
    """The fewest equal waves whose cohorts fit, or ``None`` when no member count fits.

    ``price(device_id, positions)`` gives a cohort's bytes on a card.  Waves are filled across the cards in order, as
    :func:`pack_members` fills them; members keep their roster order.
    """
    members, cards = int(members), tuple(cards)
    for waves in range(1, members + 1):
        groups = min(members, waves * len(cards))
        sizes = equal_groups(members, groups)
        if cap is not None and sizes[0] > int(cap):
            continue
        batches, first = [], 0
        for number, size in enumerate(sizes):
            card = cards[number % len(cards)]
            positions = tuple(range(first, first + size))
            need = int(price(card.device_id, positions))
            if need > card.available_bytes:
                break
            batches.append(MemberBatch(number // len(cards), card.device_id, positions,
                "ordinary_concurrent_members" if size > 1 else "ordinary_member", need, card.available_bytes, reason))
            first += size
        else:
            return tuple(batches)
        if groups == members:
            return None
    return None


@dataclass(frozen=True)
class CohortPlan:
    packing: MemberPackingPlan
    #: The MYNN width to pin for the run, or None when no member runs MYNN or the width is an operator's.
    mynn_width: int | None
    receipt: dict

    def shared_card(self, batch):
        """The admission the members of ``batch`` run under.  Each may take an equal share of the room it leaves."""
        from gpuwm.core.resident_admission import SharedCard
        spare = max(0, int(batch.available_bytes) - int(batch.required_bytes))
        return SharedCard(batch.members, int(batch.required_bytes), int(batch.available_bytes),
                          spare // max(1, batch.members))

    def run(self, execute_packing, packing, execute, **options):
        """Run the waves with MYNN at the priced width and every wave's members under their one admission."""
        from gpuwm.core.mynn_pbl_scratch import pin_mynn_column_chunk
        from gpuwm.core.resident_admission import shared_card

        def together(batch):
            with shared_card(self.shared_card(batch)):
                return execute(batch)

        if self.mynn_width is None:
            return execute_packing(packing, together, **options)
        pin_mynn_column_chunk(self.mynn_width)
        try:
            return execute_packing(packing, together, **options)
        finally:
            pin_mynn_column_chunk(None)


def plan_cohorts(fallback, *, cards, member_prices, once_bytes, each_bytes=None, cap=None, widths=(None,),
                 reason=""):
    """The cohort packing, or ``None`` where it is no better than ``fallback`` (the envelope packing).

    ``member_prices(device_id, width)`` returns every member's :class:`MemberPrice` in roster order.
    ``once_bytes`` and ``each_bytes`` map a device to the ensemble's own buffers, once for the process and for each
    member.
    """
    members = fallback.requested_members
    cards = tuple(cards)
    each_bytes = each_bytes or {}
    best = None
    for width in widths:
        table = {card.device_id: tuple(member_prices(card.device_id, width)) for card in cards}
        def price(device, positions):
            return cohort_bytes((table[device][position] for position in positions),
                                once_bytes=once_bytes.get(device, 0), each_bytes=each_bytes.get(device, 0))
        batches = pack_cohorts(members, cards, price, cap=cap, reason=reason)
        if batches is None:
            continue
        waves = max(batch.wave for batch in batches) + 1
        # The widest width wins at equal waves: it was tried first.
        if best is None or waves < best[0]:
            best = (waves, width, batches, table)
        if waves == 1:
            break
    if best is None or best[0] > fallback.waves:
        return None
    waves, width, batches, table = best
    if [(batch.device_id, batch.member_indices) for batch in batches] == [
            (batch.device_id, batch.member_indices) for batch in fallback.batches]:
        return None
    capacities = tuple(max((batch.members for batch in batches if batch.device_id == card.device_id), default=0)
                       for card in cards)
    packing = MemberPackingPlan(members, cards, capacities, batches, fallback.inventory_id, fallback.inventory_ids,
                                fallback.max_ordinary_members_per_device,
                                () if fallback.max_ordinary_members_per_device is None else capacities)
    receipt = {"schema": SCHEMA, "waves": waves, "envelope_waves": fallback.waves,
               "mynn_column_width": width,
               "batches": [{"wave": batch.wave, "device_id": batch.device_id, "members": batch.members,
                            "required_bytes": batch.required_bytes, "available_bytes": batch.available_bytes}
                           for batch in batches],
               "once_bytes": {str(card.device_id): int(once_bytes.get(card.device_id, 0)) for card in cards},
               "each_bytes": {str(card.device_id): int(each_bytes.get(card.device_id, 0)) for card in cards},
               "member_itemized_bytes": {str(device): [price.itemized_bytes for price in rows]
                                         for device, rows in table.items()},
               "basis": "each member's itemized arrays, one allocator margin, context, kernels and products once"}
    return CohortPlan(packing, width, receipt)


def cohorts_for_run(fallback, members, *, member_order, hydro_settings, cards, profiles, admissions, device_scope,
                    cap=None):
    """The cohort plan of one run's prepared members, or ``None`` where the envelope packing stands.

    ``members`` maps member IDs to prepared inputs and ``admissions`` a device to the ensemble's own memory
    components and their margin (``ordinary_ensemble_memory_model``).  Members with a ``[tiles]`` table choose
    between the card and host memory by the room they find, so they keep the packing that leaves them that room.
    """
    from gpuwm.core.mynn_pbl_scratch import (
        mynn_pricing_memory, mynn_pricing_resident_chunk, mynn_rank_chunk_candidates, resolve_mynn_column_chunk)
    from gpuwm.core.resident_main import ordinary_storage_estimate
    from gpuwm.core.streaming import options_for_domain
    from gpuwm.ensemble.optional_routing import member_settings_scope
    cards = tuple(cards)
    if fallback.waves == 1 and len(cards) == 1:
        return None
    ordered = [members[member] for member in member_order]
    domains = [domain for prepared in ordered for domain in prepared.experiment.domains]
    if (set(admissions) != {card.device_id for card in cards} or any(batch.required_bytes is None or
            batch.execution_mode == "ordinary_streamed_member" for batch in fallback.batches)
            or any(options_for_domain(domain, getattr(prepared.experiment, "tiles", None)).enabled
                   for prepared in ordered for domain in prepared.experiment.domains)):
        return None
    mynn = [domain.run for domain in domains if int(getattr(domain.run, "bl_pbl_physics", 0) or 0) == 5]
    widths = (None,)
    if mynn and len(mynn_rank_chunk_candidates(int(mynn[0].nz))) > 1:
        smallest = min(cards, key=lambda card: card.available_bytes)
        with mynn_pricing_memory(total_bytes=smallest.total_bytes, free_bytes=smallest.available_bytes):
            own = min(resolve_mynn_column_chunk(int(run.nz)) for run in mynn)
        widths = width_candidates({int(run.nx) * int(run.ny) for run in mynn}, own)
    by_device = {card.device_id: card for card in cards}

    def member_prices(device, width):
        card, known, rows = by_device[device], {}, []
        with device_scope(device), mynn_pricing_memory(total_bytes=card.total_bytes, free_bytes=card.available_bytes), \
                mynn_pricing_resident_chunk(width):
            for member, prepared in zip(member_order, ordered):
                interval = getattr(prepared, "boundary_interval_seconds", None)
                key = (id(prepared.experiment), interval, repr(hydro_settings[member]))
                if key not in known:
                    with member_settings_scope(prepared, inherited_settings=hydro_settings[member]):
                        # One wave of radiation columns: a member of a cohort widens only into its own share
                        # (gpuwm.core.resident_admission.SharedCard).
                        known[key] = member_price(ordinary_storage_estimate(prepared.experiment,
                            forcing_interval_seconds=interval, profile=profiles.get(device),
                            vram_gib=card.total_bytes / (1024 ** 3)))
                rows.append(known[key])
        return rows

    once, each = {}, {}
    for device, (external, margin) in admissions.items():
        for target, chosen in ((once, [part for part in external if part.category != "stochastic"]),
                               (each, [part for part in external if part.category == "stochastic"])):
            rows = tuple(part.inventory(1) for part in chosen)
            target[device] = sum(row["required_bytes"] for row in rows) + (margin.required_bytes(rows) if rows else 0)
    return plan_cohorts(fallback, cards=cards, member_prices=member_prices, once_bytes=once, each_bytes=each,
                        cap=cap, widths=widths, reason="ordinary members admitted to the card together")
