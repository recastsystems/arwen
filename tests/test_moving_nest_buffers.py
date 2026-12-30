"""A moving nest with more windows on the card than fit is told the largest count before anything is computed."""
from dataclasses import replace

import pytest

from gpuwm.core import preflight, streamed_relocation, streaming as st
from test_auto_admission import GIB, _tree, ap, pf
from test_root_tile_price import fast  # noqa: F401


@pytest.fixture
def moving(monkeypatch):
    """A nest of 150 x 150 that moves, nine windows of 50 x 50 on the card, and a card of our size."""
    exp = _tree(100, 150)
    root, nest = exp.domains
    exp = replace(exp, tiles=st.StreamingOptions(), domains=(root, replace(
        nest, tiles=st.StreamingOptions(mode="on", tile_nx=50, tile_ny=50, nbuffers=9))))
    monkeypatch.setattr("gpuwm.static.corridor.moving_grid_ids", lambda exp: {2})
    monkeypatch.setattr(preflight, "non_pool_device_bytes", lambda exp, *, profile=None: GIB)
    cards = []
    monkeypatch.setattr(st, "cold_admission_machine",
                        lambda machine=None, *, options=None: machine or (cards[-1] if cards else None))

    def ask(gib, **tiles):
        cards.append(ap.Machine(int(gib * GIB), 256 * GIB))
        asked = replace(exp, tiles=replace(exp.tiles, **tiles)) if tiles else exp
        return st.cold_tree_streaming_decision(asked, st.cold_tree_admission_nodes(asked))
    return exp, ask


def _needed(exp, count):
    """The bytes the whole run asks for with ``count`` windows of the nest on the card."""
    nest = exp.domains[1]
    exp = replace(exp, domains=(exp.root, replace(nest, tiles=replace(nest.tiles, nbuffers=count))))
    nodes = st.cold_tree_admission_nodes(exp)
    streamed_relocation.mark_reconstruction_nodes(nodes, exp)
    return st.decide_tree(nodes, exp.tiles).vram_spent_bytes + GIB


def test_the_largest_count_that_fits_is_named_and_runs(moving):
    exp, ask = moving
    assert ask(_needed(exp, 9) / GIB + .01).decided[1][-1].nbuffers == 9
    for count in (8, 5, 1):
        with pytest.raises(st.StreamingRefused) as refused:
            ask(_needed(exp, count) / GIB + .01)
        text = str(refused.value)
        assert f"nbuffers = {count} is the most that fits" in text and "nbuffers = 9 windows" in text
        assert text.count(". ") == 0 and "GiB" in text
    with pytest.raises(st.StreamingRefused, match="not even one such window fits"):
        ask(_needed(exp, 1) / GIB - .01)


def test_the_named_count_is_accepted(moving):
    exp, ask = moving
    room = _needed(exp, 4) / GIB + .01
    nest = exp.domains[1]
    fixed = replace(exp, domains=(exp.root, replace(nest, tiles=replace(nest.tiles, nbuffers=4))))
    with pytest.raises(st.StreamingRefused, match="nbuffers = 4 is the most"):
        ask(room)
    assert st.cold_tree_streaming_decision(fixed, st.cold_tree_admission_nodes(fixed)).decided[1][-1].nbuffers == 4


def test_a_domain_is_charged_for_the_windows_it_has(moving):
    """THE BREAKAGE: 100 x 88 cells in windows of 50 x 44 are four windows. With nbuffers = 9 for both domains the main one
    was charged for nine, and nine windows of the nest were refused on 16 GB, where eight and eight held 10.6 of 15.3 GiB."""
    exp, ask = moving
    nest = exp.domains[1]
    half = st.StreamingOptions(mode="on", tile_nx=-(-exp.root.run.nx // 2), tile_ny=-(-exp.root.run.ny // 2), nbuffers=9)

    def tree(main):
        asked = replace(exp, tiles=half, domains=(replace(exp.root, tiles=main), nest))
        nodes = st.cold_tree_admission_nodes(asked)
        streamed_relocation.mark_reconstruction_nodes(nodes, asked)
        return st.decide_tree(nodes, asked.tiles)

    nine, four, two = tree(half), tree(replace(half, nbuffers=4)), tree(replace(half, nbuffers=2))
    assert nine.decided[0][-1].ntiles == nine.decided[0][-1].nbuffers == 4
    assert nine.decided[1][-1].nbuffers == 9        # the nest has more windows than that
    assert nine.vram_spent_bytes == four.vram_spent_bytes > two.vram_spent_bytes
    assert two.decided[0][-1].nbuffers == 2


def test_one_table_for_both_domains_names_the_count_for_both(moving):
    """The breakage: nine windows of the main domain took the room, and the user was sent to a smaller tile."""
    exp, ask = moving
    table = exp.domains[1].tiles

    def both(count, own=None):
        return replace(exp, tiles=replace(table, nbuffers=count), domains=(
            exp.root, replace(exp.domains[1], tiles=own)))

    def needed(count, own=None):
        asked = both(count, own)
        nodes = st.cold_tree_admission_nodes(asked)
        streamed_relocation.mark_reconstruction_nodes(nodes, asked)
        return st.decide_tree(nodes, asked.tiles).vram_spent_bytes + GIB

    def refusal(asked, room):
        card = ap.Machine(int(room) + GIB // 100, 256 * GIB)
        with pytest.raises(st.StreamingRefused) as refused:
            st.cold_tree_streaming_decision(asked, st.cold_tree_admission_nodes(asked), machine=card)
        return str(refused.value)

    assert "nbuffers = 3 for d01 and d02 is the most that fits" in refusal(both(9), needed(3))
    assert "nbuffers = 1 for d01 and d02 is the most that fits" in refusal(both(9), needed(1))
    # A table of its own for the nest: its count is named while one window fits, then the domain that has the room.
    own = replace(table, nbuffers=4)
    assert "nbuffers = 2 is the most that fits" in refusal(both(9, own), needed(9, replace(own, nbuffers=2)))
    text = refusal(both(9, own), needed(9, replace(own, nbuffers=1)) - GIB // 10)
    assert "the 4 windows of d01 take" in text and "give d01 fewer of them" in text and "smaller tile" not in text


def test_a_nest_that_stands_still_asks_no_card(moving, monkeypatch):
    exp, ask = moving
    monkeypatch.setattr("gpuwm.static.corridor.moving_grid_ids", lambda exp: set())
    monkeypatch.setattr(st, "cold_admission_machine", lambda *a, **k: pytest.fail("no card is read"))
    assert st.cold_tree_streaming_decision(exp, st.cold_tree_admission_nodes(exp)).decided[1][-1].nbuffers == 9


def test_an_unread_card_refuses_nothing(moving):
    exp, _ = moving
    assert st.cold_tree_streaming_decision(exp, st.cold_tree_admission_nodes(exp)).decided[1][-1].nbuffers == 9


def test_the_check_page_gives_the_same_sentence(moving):
    exp, _ = moving
    small = ap.Machine(int(_needed(exp, 4) + GIB // 100), 256 * GIB)
    assert "nbuffers = 4 is the most that fits" in st.tree_road_plan(exp, machine=small).refusal
    assert st.tree_road_plan(exp, machine=ap.Machine(64 * GIB, 256 * GIB)).refusal is None


def _claim(nbuffers, tile=(50, 44), **run):
    """The bytes a moving nest of 150 x 132 x 49 reserves for its windows and its rebuilds, and the older price."""
    exp = _tree(100, 150)
    root, nest = exp.domains
    settings = dict(ny=132, mp_physics=10, bl_pbl_physics=5, sf_sfclay_physics=5, sf_surface_physics=2, **run)
    exp = replace(exp, domains=(root, replace(nest, run=replace(nest.run, **settings))))
    node = next(n for n in st.cold_tree_admission_nodes(exp) if int(n.cfg.grid_id) == 2)
    node._streamed_reconstruction_required, node._reconstruction_p_top = True, float(exp.vertical.p_top)
    options = st.StreamingOptions(mode="on")
    decision = st.StreamingDecision(True, "test", *tile, nbuffers, 18, detail={})
    older = streamed_relocation.reconstruction_claim(node, decision, options)
    node._tile_ledger_exp = exp
    return streamed_relocation.reconstruction_claim(node, decision, options), older


def test_the_reservation_is_what_the_windows_hold_and_not_what_whole_domains_do(fast):
    """THE BREAKAGE: one window of 86 x 80 x 49 reserved 5,472 MiB and used 856, so a card of 10 GiB refused the nest."""
    claim, older = _claim(1)
    assert 856 * 2**20 < claim < older / 3
    more, dearer = _claim(3)
    assert 2 * 600 * 2**20 < more - claim < dearer - older


def test_a_suite_the_ledger_does_not_cover_keeps_the_older_price(monkeypatch, fast):
    from gpuwm.core.prepared_tile_memory import PreparedTileMemory
    monkeypatch.setattr(PreparedTileMemory, "root_route", property(lambda self: False))
    claim, older = _claim(1)
    assert claim == older


class _Block(int):
    """What a pool hands out: its size, and the address the reservation keeps."""
    ptr = 0


class _Pool:
    """A card with ``room`` bytes, and the pool on it."""

    def __init__(self, room):
        self.room, self.limit, self.total, self.used = room, 0, 0, 0

    def set_limit(self, *, size):
        self.limit = size

    def get_limit(self):
        return self.limit

    def total_bytes(self):
        return self.total

    def malloc(self, size):
        new = max(0, self.used + size - self.total)
        if self.total + new > min(self.room, self.limit):
            raise MemoryError(size)
        self.total, self.used = self.total + new, self.used + size
        if self.used == size == self.limit:     # the one block the reservation starts with goes back into the pool
            self.used = 0
        return _Block(size)


@pytest.mark.parametrize("most,room,fits", [(None, 4096, True), (None, 1024, False), (2048, 4096, True), (1100, 4096, False)])
def test_a_count_that_comes_out_short_takes_what_the_card_or_the_user_leaves(monkeypatch, capsys, most, room, fits):
    import sys
    from contextlib import nullcontext
    from types import SimpleNamespace
    from gpuwm.ingest.reconstruction_store import ReconstructionReservation
    pool = _Pool(room)
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(cuda=SimpleNamespace(
        MemoryPool=lambda: pool, Stream=SimpleNamespace(null=nullcontext()),
        memory=SimpleNamespace(OutOfMemoryError=MemoryError), runtime=SimpleNamespace(deviceSynchronize=lambda: None))))
    held = ReconstructionReservation(1024, most_bytes=most)
    assert held.malloc(1000) == 1000
    if not fits:
        with pytest.raises(MemoryError):
            held.malloc(512)
        return
    assert held.malloc(512) == 512 and held.malloc(256) == 256
    assert held.budget_bytes == 1024 and pool.total == 1768
    said = capsys.readouterr().err
    assert said.count("needs more card memory than its plan has") == 1


def test_a_limit_of_the_user_is_the_end_of_it(moving):
    exp, ask = moving
    nodes, limit = st.cold_tree_admission_nodes(exp), int(20 * GIB)
    streamed_relocation.mark_reconstruction_nodes(nodes, exp)
    nest = exp.domains[1]
    exp = replace(exp, tiles=replace(exp.tiles, vram_budget_bytes=limit),
                  domains=(exp.root, replace(nest, tiles=replace(nest.tiles, nbuffers=2))))
    nodes = st.cold_tree_admission_nodes(exp)
    streamed_relocation.mark_reconstruction_nodes(nodes, exp)
    tree = st.decide_tree(nodes, exp.tiles)
    row, detail = next((d, d.detail) for *_, d in tree.decided if d.nbuffers == 2 and d.stream)
    own = detail["claim_bytes"] + detail["corridor_claim_bytes"]
    others = tree.vram_spent_bytes - own + tree.process_overhead_bytes + tree.radiation_transient_bytes
    assert detail["reconstruction_most_bytes"] + others == limit
    without = st.decide_tree(nodes, replace(exp.tiles, vram_budget_bytes=None))
    assert not any("reconstruction_most_bytes" in d.detail for *_, d in without.decided)


def test_auto_keeps_the_rebuild_back_only_while_the_nest_is_whole(moving, fast):
    """THE BREAKAGE: a nest that runs in windows is built anew inside its own reservation, and auto kept the room for a
    whole nest back beside it: refused on 10 GiB, where "--tiles on" ran it."""
    exp, _ = moving
    root, nest = exp.domains
    exp = replace(exp, tiles=st.StreamingOptions(mode="auto"), domains=(
        replace(root, run=replace(root.run, nx=154, ny=154)),
        replace(nest, tiles=None, run=replace(nest.run, nx=396, ny=396))))

    def asked(gib):
        nodes = st.cold_tree_admission_nodes(exp)
        try:
            tree = st.cold_tree_streaming_decision(exp, nodes, machine=ap.Machine(int(gib * GIB), 256 * GIB))
        except (st.StreamingRefused, ap.CannotPlan):
            return None
        rows = {int(node.cfg.grid_id): decision for node, *_, decision in tree.decided}
        assert tree.process_overhead_bytes + tree.vram_spent_bytes + tree.radiation_transient_bytes <= gib * GIB
        return rows[2].ntiles if rows[2].stream else 1

    counts = [asked(gib) for gib in (8, 9, 10, 11, 12, 14, 16)]
    runs = [count for count in counts if count]
    assert runs and counts[-len(runs):] == runs, counts         # a larger card is never refused where a smaller one runs
    assert runs == sorted(runs, reverse=True), counts           # nor does it take more windows
    assert counts[2], counts


def test_the_main_domains_windows_are_weighed_by_their_blocks(moving, fast):
    """THE BREAKAGE: nine windows of a main domain at rest were charged 12 GiB where 2.6 were taken, so the sentence for
    the nest that moves refused nine and nine on 16 GiB and named six."""
    exp, ask = moving
    fixed = st.StreamingOptions(mode="on", tile_nx=50, tile_ny=50, nbuffers=9)
    suite = dict(mp_physics=10, bl_pbl_physics=5, sf_sfclay_physics=5, sf_surface_physics=2, ra_lw_physics=4, ra_sw_physics=4,
                 ra_physics=0, ra_rrtmg_variant="rte-rrtmgp")
    exp = replace(exp, tiles=fixed, domains=tuple(replace(d, tiles=None, run=replace(d.run, **suite)) for d in exp.domains))
    nodes = st.cold_tree_admission_nodes(exp)
    streamed_relocation.mark_reconstruction_nodes(nodes, exp)
    tree = st.decide_tree(nodes, exp.tiles)
    for row in tree.decided:
        detail = row[-1].detail
        charged, held = detail["claim_bytes"] + detail["corridor_claim_bytes"], st._on_the_card(row)
        assert held == charged if row[0].parent else held < charged, (held, charged)
        assert [st._on_the_card(row, count) for count in (1, 4, 8)] == sorted(st._on_the_card(row, c) for c in (1, 4, 8))
        assert st._on_the_card(row, 8) <= held
    needed = sum(st._on_the_card(row) for row in tree.decided)
    assert needed < tree.vram_spent_bytes
    assert st._too_many_buffers(tree, needed) is None
    assert "the most that fits" in st._too_many_buffers(tree, needed - 1)


def test_a_nest_that_moves_is_divided_with_its_main_domain(moving, fast):
    """THE BREAKAGE: a nest that moves had the older price beside it, 3.1 GiB for the process and 2.7 GiB for a radiation
    call, and 8 GiB refused every one that did not fit whole."""
    from test_nested_run_price import PROFILE
    exp, _ = moving
    root, nest = exp.domains
    asked = replace(exp, tiles=st.StreamingOptions(mode="auto"), domains=(
        replace(root, run=replace(root.run, nx=154, ny=154)), replace(nest, tiles=None, run=replace(nest.run, nx=300, ny=300))))
    counts = []
    for gib in (8, 9, 10, 12, 16):
        tree = st.cold_tree_streaming_decision(asked, st.cold_tree_admission_nodes(asked), machine=ap.Machine(
            int(gib * GIB), 256 * GIB, device_profile=PROFILE))
        assert tree.process_overhead_bytes + tree.vram_spent_bytes + tree.radiation_transient_bytes <= gib * GIB
        row = tree.decided[-1][-1]
        counts.append(row.ntiles if row.stream else 1)
        if row.stream:      # what the run reserves is what the plan has for it
            assert row.detail["reconstruction_default_allocator_bytes"] == row.detail["claim_bytes"] > 0
    assert counts == sorted(counts, reverse=True), counts


@pytest.mark.parametrize("both", [False, True], ids=["the-nest-in-windows", "one-table-for-both"])
def test_the_door_asks_for_what_the_run_accepts(moving, fast, both):
    """THE BREAKAGE: the door had the older table for windows of a fixed size, 18,745 MiB for a run that held 11,024."""
    from test_nested_run_price import PROFILE
    exp, _ = moving
    if both:
        nest = exp.domains[1]
        exp = replace(exp, tiles=nest.tiles, domains=(exp.root, replace(nest, tiles=None)))

    def card(room):
        return ap.Machine(int(room), 256 * GIB, device_profile=PROFILE)
    plan = st.tree_road_plan(exp, machine=card(64 * GIB),
                             resident_estimate=preflight.admission_estimate(exp, machine=card(64 * GIB)))
    price = plan.peak_vram_bytes
    assert plan.usable and price == plan.fixed_windows_bytes and "windows of the size" in plan.summary()
    assert st.cold_tree_streaming_decision(exp, st.cold_tree_admission_nodes(exp), machine=card(price)) is not None
    with pytest.raises(st.StreamingRefused):
        st.cold_tree_streaming_decision(exp, st.cold_tree_admission_nodes(exp), machine=card(price - 1))
