"""What a nested run holds on one card, domain by domain, and which of its domains run in windows.

THE BREAKAGE: a nested run in windows was priced by a table that knows a process and not its domains: 2.50 GiB for the
process and 2.74 GiB for a radiation call, before the first cell. A main domain of 154 x 156 at 1 km with a nest of
180 x 180 was billed 9,083 MiB for windows that held 3,218, and with a nest of 300 x 300 it was refused on 8 GB.

Here every domain in windows is priced from the ledger a single main domain has (:mod:`gpuwm.core.root_tile_price`), and
the domains in one piece from the envelope of the whole run. The domains step one after the other, so what they keep adds
up and only the largest call counts. A nest steps three or six times where the main domain steps once, so the whole run
is looked at: a small main domain in windows can leave its nest whole.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, replace

#: Milliseconds a column of 49 levels takes in a step, and what each window adds (each domain, where it is in one piece):
#: in one piece, in windows with one buffer, in windows with two. Fitted to thirteen runs on an RTX 5080, 30 Dec 2026:
#: 154 x 156 and 300 x 300 at 1 km, each with a nest of 180 x 180 or 300 x 300, in 2 to 10 windows, 32 to 687 ms a step.
#: Only their ratio decides anything.
WHOLE_MS, ONE_BUFFER_MS, TWO_BUFFERS_MS = (.00015, 3.), (.0006, 10.), (.0004, 6.)
#: Layouts of the whole run that are looked at one by one; above it one domain gives way after the other.
LAYOUTS = 20000
#: What the step graphs of each further buffer hold beside the pool. 154 x 156 with a nest of 180 x 180, both in windows, on
#: an RTX 5080, 30 Dec 2026: 1,066 MiB beside the pool with one buffer each and 1,310 with two; one domain alone 822.
GRAPHS_BYTES = 160 << 20


@dataclass(frozen=True)
class Layout:
    """One domain in one piece (``shape`` is None) or in equal windows; bytes of the card, but ``host`` and ``ring``."""

    ms: float
    stays: int = 0
    call: int = 0
    columns: int = 0
    corridor: int = 0
    host: int = 0
    ring: int = 0
    nbuffers: int = 1
    shape: tuple | None = None

    @property
    def costs(self):
        return self.stays + self.corridor, self.call, self.columns, self.host + self.ring


class NestedPrice:
    """The price of the domains of ``exp`` on a card with ``profile``."""

    #: Rows a domain has for itself beside its buffers, and rows the card holds once for all of them.
    OWN = ("template_resident_bytes", "forcing_bank_bytes", "neighbour_strips_bytes", "window_bands_bytes",
           "pbl_tendency_bytes", "packed_forcing_bytes")
    ONCE = ("k_tables_bytes", "physics_tables_bytes", "second_k_tables_bytes", "single_tables_bytes", "packing_bytes")
    OUTSIDE = ("cuda_context_bytes", "local_memory_bytes", "kernel_code_bytes", "cumulus_heap_bytes",
               "cumulus_stack_bytes")

    def __init__(self, exp, profile, intervals):
        self.exp, self.profile, self.intervals = exp, profile, int(intervals or 1)
        self._models, self._terms = {}, {}

    def model(self, dc):
        """The ledger of ``dc`` as a main domain: a nest's windows take the same steps, its edges are the corridor's."""
        if dc.grid_id not in self._models:
            from gpuwm.core.prepared_tile_memory import PreparedTileMemory
            from gpuwm.core.streaming import StreamingOptions
            options = StreamingOptions(mode="on")
            alone = replace(dc, grid_id=1, parent_id=0, follow=None, run=replace(dc.run, specified=True, nested=False))
            self._models[dc.grid_id] = PreparedTileMemory(
                replace(self.exp, domains=(alone,), tiles=options), self.profile, self.intervals, options=options)
        return self._models[dc.grid_id]

    def applies(self, dc) -> bool:
        """Whether the ledger of a main domain prices the windows of this one."""
        return self.model(dc).root_route

    def terms(self, dc, window, nbuffers) -> dict:
        key = dc.grid_id, window, nbuffers
        if key not in self._terms:
            self._terms[key] = self.model(dc).terms(window[0] * window[1] * int(dc.run.nz), nbuffers, window)
        return self._terms[key]

    def domain(self, dc, window, nbuffers) -> tuple[int, int, int]:
        """``(what stays between the calls, what the largest call of a step adds, the workspace of its column schemes)``
        for windows of this size."""
        from gpuwm.core.root_tile_price import physics_block
        terms = self.terms(dc, window, nbuffers)
        # Every buffer of every domain keeps its physics block (gpuwm.core.transient_block) while the others step:
        # counted in the call, as for a main domain alone, a run of two domains held 123 MiB more than this said.
        call = (terms["buffer/step_transient_bytes"] - physics_block(self.model(dc), *window)
                + terms.get("buffer/radiation_named_storage_bytes", 0))
        columns = terms.get("buffer/column_workspace_bytes", 0)
        buffer = math.ceil(terms["buffers_bytes"] / nbuffers) - call - columns
        return (nbuffers * buffer + (nbuffers - 1) * call + sum(terms.get("fixed/" + n, 0) for n in self.OWN), call,
                nbuffers * columns)

    def _most(self, names):
        rows = [self.terms(dc, (int(dc.run.nx), int(dc.run.ny)), 1) for dc in self.exp.domains]
        return sum(max(row.get("fixed/" + name, 0) for row in rows) for name in names)

    @property
    def once(self) -> int:
        return self._most(self.ONCE) + self.workspace

    @property
    def workspace(self) -> int:
        """The radiation workspace the domains share: taken only where a spectrum runs in the ordinary solver."""
        from gpuwm.config import radiation_scheme_ids
        from gpuwm.core.preflight import _workspace_total_bytes
        from gpuwm.core.rrtmgp import paired_radiation
        top = self.exp.vertical.p_top
        return max((_workspace_total_bytes(int(dc.run.nz), self.exp.column_chunk, top) for dc in self.exp.domains
                    if 4 in radiation_scheme_ids(dc.run) and not paired_radiation(dc.run.nz, top)), default=0)

    def outside(self, chosen) -> int:
        return self._most(self.OUTSIDE) + GRAPHS_BYTES * (sum(one.nbuffers for one in chosen) - 1)

    def _columns_in_one_piece(self, ids) -> int:
        """The workspace of the column schemes that the envelope of the domains ``ids`` has in it."""
        from gpuwm.core.preflight import column_workspace_bytes
        if ids not in self._terms:
            self._terms[ids] = max(column_workspace_bytes(self.model(dc).experiment, profile=self.profile)
                                   for dc in self.exp.domains if dc.grid_id in ids)
        return self._terms[ids]

    def peak(self, chosen, whole_of) -> int:
        """What the process holds at most with these layouts; ``whole_of(ids)`` prices the domains in one piece."""
        from gpuwm.core.root_tile_price import held_bytes
        beside = self.outside(chosen)
        whole = frozenset(int(dc.grid_id) for dc, one in zip(self.exp.domains, chosen) if one.shape is None)
        windows = [one for one in chosen if one.shape is not None]
        stays, call = sum(one.stays + one.corridor for one in windows), max((one.call for one in windows), default=0)
        # The column schemes of the domains run one after the other in one workspace (preflight.column_workspace_bytes).
        columns = max((one.columns for one in windows), default=0)
        nbuffers = max((one.nbuffers for one in windows), default=1)

        def held(used):         # by the domain whose pool keeps the largest share beside what is in use
            return max(held_bytes(self.model(dc), used, nbuffers) for dc in self.exp.domains)

        if not whole:
            return held(self.once + stays + call + columns) + beside
        envelope, transient, outside = whole_of(whole)
        if not windows:
            return envelope
        # The largest call of all counts once; the envelope of the domains in one piece has theirs already.
        columns = max(0, columns - self._columns_in_one_piece(whole))
        return (envelope + held(self.once + stays + max(0, call - transient) + columns)
                + max(0, beside - outside))


def _moves(node) -> bool:
    return bool(getattr(node, "_streamed_reconstruction_required", False))


def _in_one_block(node) -> bool:
    """Whether its windows and the piece that builds it, at a move or at its birth, are one block of the card.

    THE BREAKAGE: a nest that waits for its birth was priced like one that stands, without this block. The plan was taken,
    and the run stopped at the birth with KeyError: 'reconstruction_default_allocator_bytes'.
    """
    from gpuwm.core.streaming import _holds_one_window_more
    return _holds_one_window_more(node)


def _layouts(price, node, choice, machine, steps):
    """The ways one domain can run, the fastest first, none that another one beats in time and in every price."""
    from gpuwm.core import streaming
    from gpuwm.core.nest_stream import corridor_claim_bytes
    from tilestream import autoplan
    from tilestream.rings import build_ring_plan
    dc, cfg = node.cfg, node.cfg.run
    levels, found = steps * int(cfg.nz) / 49, []
    if choice.mode != "on":
        found.append(Layout(levels * int(cfg.nx) * int(cfg.ny) * WHOLE_MS[0] + steps * WHOLE_MS[1]))
    if choice.mode != "off" and autoplan.fixed_edges_eligible(cfg, choice) and price.applies(dc):
        fp = autoplan.host_snapshot_reserve(streaming.radiation_footprint(cfg, choice))
        aligned = autoplan.align_host_rows(cfg, choice)
        fp = autoplan.with_aligned_rows(fp, cfg) if aligned else fp
        store = math.ceil(fp.store_bytes(int(cfg.nx) * int(cfg.ny) * int(cfg.nz)))
        limit = autoplan.MAX_REDUNDANCY if choice.max_redundancy is None else choice.max_redundancy
        # A list: looked through once for one buffer, the shapes were used up, and no nested run ever got two.
        shapes = list(autoplan._window_shapes(cfg, int(streaming._halo_for(cfg, choice)), limit, fp.align_writeback))
        for nb in (1, 2) if choice.nbuffers is None else (int(choice.nbuffers),):
            column, window = ONE_BUFFER_MS if nb == 1 else TWO_BUFFERS_MS
            timed = sorted((ax * ay * (levels * wx * wy * column + steps * window), wx * wy, tx, ty, ax, ay, wx, wy, halo, red)
                           for tx, ty, ax, ay, wx, wy, halo, red in shapes)
            least = math.inf
            for ms, columns, tx, ty, ax, ay, wx, wy, halo, red in timed:
                if columns >= least:        # slower than another one and no smaller: a price takes milliseconds
                    continue
                least = columns
                arena = build_ring_plan(autoplan._host_tile_specs(cfg, tx, ty, halo, fp.align_writeback),
                                        prefetch_depth=min(nb, ax * ay) - 1)
                ring = math.ceil(store * 1.05 * max(arena.plane_cells.values()) / (int(cfg.nx) * int(cfg.ny)))
                stays, call, workspace = price.domain(dc, (wx, wy), min(nb, ax * ay))
                if _in_one_block(node):
                    # Its windows and the slab that builds it are one block, and its calls run in it.
                    stays, call = _claim(node, choice, (tx, ty, halo, min(nb, ax * ay)), {}), 0
                shape = tx, ty, ax * ay, wx, wy, halo, red, fp.align_writeback
                corridor = (0 if node.parent is None else int(corridor_claim_bytes(node, decision=streaming.StreamingDecision(
                    True, "corridor of these windows", tx, ty, min(nb, ax * ay), halo))))
                # The old and the new place of a nest that moves are in main memory together for a moment.
                host = 2 * store + ring if _moves(node) else store
                found.append(Layout(ms, stays, call, workspace, corridor, host, ring, min(nb, ax * ay), shape))
    kept = []
    for one in sorted(found, key=lambda one: (one.ms, one.costs)):
        if one.shape is None or not any(k.shape is not None and all(a <= b for a, b in zip(k.costs, one.costs))
                                        for k in kept):
            kept.append(one)
    return kept


def _claim(node, choice, windows, detail) -> int:
    """The block a nest that moves or is born in windows takes for windows of this size; ``detail`` gets what the run reserves by."""
    from types import SimpleNamespace
    from gpuwm.core.streamed_relocation import reconstruction_claim
    tx, ty, halo, nbuffers = windows
    return reconstruction_claim(node, SimpleNamespace(tile_nx=tx, tile_ny=ty, halo=halo, nbuffers=nbuffers, detail=detail), choice)


def _search(ladders, holds):
    """The fastest layouts, one for every domain, that ``holds`` accepts, or None."""
    if math.prod(len(ladder) for ladder in ladders) <= LAYOUTS:
        order = sorted(itertools.product(*ladders), key=lambda chosen: sum(one.ms for one in chosen))
        return next((chosen for chosen in order if holds(chosen)), None)
    at = [0] * len(ladders)
    while True:
        chosen = tuple(ladder[i] for ladder, i in zip(ladders, at))
        if holds(chosen):
            return chosen
        # The domain that gives the most memory for the time it loses goes one layout further.
        gains = [((ladder[i].costs[0] + ladder[i].costs[1] - ladder[i + 1].costs[0] - ladder[i + 1].costs[1]
                   if ladder[i].shape is not None else math.inf) / max(1e-9, ladder[i + 1].ms - ladder[i].ms), k)
                 for k, (ladder, i) in enumerate(zip(ladders, at)) if i + 1 < len(ladder)]
        if not gains:
            return None
        at[max(gains)[1]] += 1


def _steps(nodes) -> dict:
    """Steps of every domain for one of the main domain."""
    found = {}
    for node in nodes:
        parent = 1 if node.parent is None else found[int(node.parent.cfg.grid_id)]
        found[int(node.cfg.grid_id)] = parent * (1 if node.parent is None else int(node.cfg.parent_time_step_ratio))
    return found


def asked(nodes, per_domain, exp, estimate) -> bool:
    """Whether this module may divide the run; asked before a card is read. Not for windows whose
    size the user fixed, split runs and stores that are not in main memory."""
    return not (exp is None or estimate is None or len(nodes) < 2 or len(exp.domains) != len(nodes)
                or exp.nudging is not None or getattr(exp.devices, "enabled", False)
                or any(_in_one_block(node) and getattr(node, "_tile_ledger_exp", None) is None for node in nodes)
                or any(choice.tile_nx is not None or choice.store != "host" for choice in per_domain if choice.mode != "off"))


def least(nodes, per_domain, *, exp, estimate, machine, whole_of, **_):
    """The smallest budget :func:`decide` accepts for this run, or None where it does not price it.

    THE BREAKAGE: a run of 161 x 141 and 145 x 145 that takes 2,406 MiB in windows was refused at 2,000 for a floor of
    6,656 MiB, which is the older table's and which no part of that run comes near.
    """
    profile = getattr(machine, "device_profile", None)
    if profile is None or not asked(nodes, per_domain, exp, estimate):
        return None
    from gpuwm.core import streaming
    price = NestedPrice(exp, profile, estimate.retained_forcing_intervals)
    steps, seen = _steps(nodes), {}
    ladders = [_layouts(price, node, choice, machine, steps[int(node.cfg.grid_id)]) for node, choice in zip(nodes, per_domain)]
    room = int(machine.host_budget_bytes) - streaming._boundary_series_host_bytes(nodes[0].cfg.run)
    if math.prod(map(len, ladders)) > LAYOUTS:      # of many domains the two smallest ways of each
        ladders = [sorted(ladder, key=lambda one: one.costs[:3])[:2] for ladder in ladders]

    def whole(ids):
        if ids not in seen:
            seen[ids] = whole_of(ids)
        return seen[ids]

    return min((price.peak(some, whole) for some in itertools.product(*ladders)
                if any(one.shape is not None for one in some) and sum(one.host + one.ring for one in some) <= room), default=None)


def _in_windows(node, choice, one, budget, detail):
    """The decision for a domain that runs in the windows of ``one``."""
    from gpuwm.core import streaming
    tx, ty, count, wx, wy, halo, red, aligned = one.shape
    detail.update(balanced_window=(wx, wy), host_ring_bytes=one.ring, align_writeback=aligned)
    if _in_one_block(node):
        _claim(node, choice, (tx, ty, halo, one.nbuffers), detail)
    return streaming.StreamingDecision(
        True, "the fastest windows of the whole nested run this card holds", store="host", write_mode="ring",
        tile_nx=tx, tile_ny=ty, halo=halo, ntiles=count, nbuffers=one.nbuffers, redundancy=red,
        resident_bytes=one.stays, budget_bytes=int(budget), detail=detail)


def for_a_birth(node, choice, *, exp, machine, room):
    """The fastest windows a nest can be born in with ``room`` bytes of the card, or None where they cannot be priced.

    THE BREAKAGE: the walk over the tree took the largest tile first and then held its second window back. A nest of 600 x
    600 got 8 windows with 6 GB for it and 180 with 6.5, by the reckoning above seven times slower.
    """
    from gpuwm.core import streaming
    from gpuwm.core.preflight import MEASURED_LOCAL_MEMORY_PROFILE
    if choice.tile_nx is not None or getattr(node, "_tile_ledger_exp", None) is None:
        return None
    price = NestedPrice(exp, getattr(machine, "device_profile", None) or MEASURED_LOCAL_MEMORY_PROFILE, 1)
    for one in _layouts(price, node, choice, machine, 1):
        if one.stays + one.corridor <= room and one.host + one.ring <= int(machine.pinned_budget_bytes):
            detail = {"host_claim_bytes": one.host + one.ring, **streaming._acoustic_detail(node.cfg.run, choice),
                      "road": "streamed", "claim_bytes": one.stays, "corridor_claim_bytes": one.corridor,
                      "configured_mode": choice.mode}
            return _in_windows(node, choice, one, room, detail)
    return None


def decide(nodes, per_domain, *, exp, estimate, machine, budget, whole_of, admission=None):
    """The fastest way the whole nested run fits ``budget``, as the walk over its domains gives it, or None.

    None where :func:`asked` says no, and for a suite whose blocks were not all read.
    """
    from gpuwm.core import streaming
    profile = getattr(machine, "device_profile", None)
    if profile is None or not asked(nodes, per_domain, exp, estimate):
        return None
    price = NestedPrice(exp, profile, estimate.retained_forcing_intervals)
    steps, ladders = _steps(nodes), []
    for node, choice in zip(nodes, per_domain):
        ladders.append(_layouts(price, node, choice, machine, steps[int(node.cfg.grid_id)]))
        if not ladders[-1]:
            return None
    seen, room = {}, int(machine.host_budget_bytes)
    tables = streaming._boundary_series_host_bytes(nodes[0].cfg.run)

    def whole(ids):
        if ids not in seen:
            seen[ids] = whole_of(ids)
        return seen[ids]

    # With an ``admission`` the run was weighed in one piece before, and it did not fit. THE BREAKAGE: 34 MiB too large for that
    # check and 313 smaller by the sum here, a run was told that it fits whole, and got 3 and 20 windows from the older price.
    chosen = _search(ladders, lambda some: (admission is None or any(one.shape is not None for one in some))
                     and sum(one.host + one.ring for one in some) + tables <= room and price.peak(some, whole) <= budget)
    if chosen is None or all(one.shape is None for one in chosen):
        return None
    peak, call = price.peak(chosen, whole), max(one.call for one in chosen if one.shape is not None)
    itemized = {int(d.grid_id): int(d.resident_bytes) for d in estimate.domains}
    claims = [itemized[int(node.cfg.grid_id)] if one.shape is None else one.stays for node, one in zip(nodes, chosen)]
    corridors = [one.corridor for one in chosen]
    outside = price.outside(chosen)
    shared = peak - outside - call - sum(claims) - sum(corridors)
    spent = host_spent = 0
    decided = []
    for k, (node, choice, one, claim) in enumerate(zip(nodes, per_domain, chosen, claims)):
        detail = {"host_claim_bytes": one.host + one.ring, **streaming._acoustic_detail(node.cfg.run, choice)}
        claim += shared if k == 0 else 0
        if one.shape is None:
            decision = streaming.StreamingDecision(
                False, "in one piece beside the windows of this run", resident_bytes=claims[k], budget_bytes=int(budget),
                detail=detail)
        else:
            decision = _in_windows(node, choice, one, budget, detail)
        decision.detail.update(
            road="resident" if one.shape is None else "streamed", claim_bytes=int(claim), corridor_claim_bytes=one.corridor,
            budget_spent_before_bytes=int(spent), host_spent_before_bytes=int(host_spent),
            tree_process_overhead_bytes=outside, configured_mode=choice.mode)
        if k == 0:
            decision.detail["shared_bytes"] = int(shared)
        if admission is not None and choice.mode == "auto":
            decision.detail["resident_admission"] = dict(
                admission, selected_streamed=one.shape is not None, preference_changed=False, planning_attempts=1,
                resident_subset_envelope_bytes=0, configured_mixed_envelope_bytes=int(peak))
        spent += int(claim) + one.corridor
        host_spent += one.host + one.ring
        decided.append((node, node.cfg.run, choice, machine, decision))
    if any(choice.vram_budget_bytes is not None for choice in per_domain) and any(map(_in_one_block, nodes)):
        streaming._leave_to_movers(decided, int(budget) - int(peak))
    return streaming.TreeDecision(
        decided=decided, priced=True, process_overhead_bytes=outside, radiation_transient_bytes=int(call),
        total_budget_bytes=int(budget), vram_spent_bytes=int(spent), host_spent_bytes=int(host_spent),
        host_budget_bytes=int(machine.host_budget_bytes), configured_mixed_envelope_bytes=int(peak))
