"""A nested run in windows is priced domain by domain from the ledger of a main domain, and the whole run is looked at."""
import json
import re
from dataclasses import replace

import pytest

from gpuwm.core import nested_run_price as nrp, preflight, streaming as st
from gpuwm.core.nested_run_price import Layout, NestedPrice
from gpuwm.core.root_tile_price import held_bytes, physics_block
from gpuwm.experiment import load_experiment
from test_root_tile_price import SHARED, THOMPSON, fast  # noqa: F401  (a fixture)
from tilestream import autoplan as ap

GIB, MIB = 1024 ** 3, 1024 ** 2
PROFILE = preflight.DeviceLocalMemoryProfile("RTX 5080", 84, 1536, compile_platform=("120", "13.4.92"))


@pytest.fixture
def _exp(tmp_path, fast):  # noqa: F811
    """1 km with a square nest in its middle, both with the listed suite: Thompson, MYNN, RUC and the RTE radiation."""
    def make(main=(154, 156), nest=180, ratio=3, **suite):
        nx, ny = main
        rows = ["[experiment]", 'name = "nested price"', "start_time = 2024-05-21T18:00:00", "run_seconds = 3600.0",
                "spec_bdy_width = 5", "restart_interval_s = 0.0", "feedback = 0", "smooth_option = 0", "blend_width = 5",
                "[projection]", 'map_proj = "lambert"', "ref_lat = 40.0", "ref_lon = -97.0", "truelat1 = 38.5",
                "truelat2 = 38.5", "stand_lon = -97.5", "[shared]"]
        rows += [f"{key} = {json.dumps(value)}" for key, value in {**SHARED, **THOMPSON, **suite}.items()]
        both = {"history_interval_s": 900.0, "radt": 15.0, "cu_physics": 0}
        for own in ({"grid_id": 1, "parent_id": 0, "i_parent_start": 1, "j_parent_start": 1, "parent_grid_ratio": 1,
                     "parent_time_step_ratio": 1, "nx": nx, "ny": ny, "time_step": 5, "dx": 1000.0, "specified": True,
                     "nested": False, **both},
                    {"grid_id": 2, "parent_id": 1, "i_parent_start": (nx - nest // ratio) // 2 + 1,
                     "j_parent_start": (ny - nest // ratio) // 2 + 1, "parent_grid_ratio": ratio,
                     "parent_time_step_ratio": ratio, "nx": nest, "ny": nest, "specified": False, "nested": True, **both}):
            rows += ["[[domain]]"] + [f"{key} = {json.dumps(value)}" for key, value in own.items()]
        path = tmp_path / "nested.toml"
        path.write_text("\n".join(rows) + "\n")
        return load_experiment(path)
    return make


def _price(exp):
    return NestedPrice(exp, PROFILE, 2)


def _decide(exp, gib, mode="on"):
    exp = replace(exp, tiles=st.StreamingOptions(mode=mode))
    machine = ap.Machine(int(gib * GIB), 256 * GIB, device_profile=PROFILE)
    return st.cold_tree_streaming_decision(exp, st.cold_tree_admission_nodes(exp), machine=machine)


def test_every_domain_keeps_its_own_physics_block_while_the_others_step(_exp):
    # Breakage: the block was counted once, in the largest call, and a run of two domains held 123 MiB more than planned.
    exp = _exp()
    price = _price(exp)
    windows = ((154, 96), (180, 108))
    chosen = [Layout(0., *price.domain(dc, window, 1), shape=(1,)) for dc, window in zip(exp.domains, windows)]
    blocks = [physics_block(price.model(dc), *window) for dc, window in zip(exp.domains, windows)]
    assert min(blocks) > 100 * MIB
    used = price.once + sum(one.stays for one in chosen) + max(one.call for one in chosen) + max(
        one.columns for one in chosen)
    assert price.peak(chosen, None) == held_bytes(price.model(exp.root), used, 1) + price.outside(chosen)
    for one, block, dc, window in zip(chosen, blocks, exp.domains, windows):
        terms = price.terms(dc, window, 1)
        assert one.stays + one.call + one.columns == terms["buffers_bytes"] + sum(terms.get("fixed/" + n, 0) for n in price.OWN)
        assert one.call == terms["buffer/step_transient_bytes"] + terms["buffer/radiation_named_storage_bytes"] - block


def test_the_radiation_workspace_is_priced_only_where_a_solver_takes_it(_exp, monkeypatch):
    exp = _exp()
    assert _price(exp).workspace == 0                          # 49 levels: the paired solvers bring their own arrays
    monkeypatch.setattr("gpuwm.core.rrtmgp.paired_radiation", lambda *a, **k: False)
    assert _price(exp).workspace > 300 * MIB


def test_a_nested_run_that_8_gib_hold_is_not_refused(_exp):
    # Breakage: 2.50 GiB for a process and 2.74 GiB for a radiation call were charged before the first cell, and
    # 154 x 156 with 180 x 180 was refused at 8 GiB although its windows hold 3.2 GiB.
    tree = _decide(_exp(), 8)
    assert all(row[-1].stream for row in tree.decided)
    assert [row[-1].ntiles for row in tree.decided] == [2, 2]
    assert tree.configured_mixed_envelope_bytes <= 8 * GIB
    spent = tree.process_overhead_bytes + tree.vram_spent_bytes + tree.radiation_transient_bytes
    assert abs(spent - tree.configured_mixed_envelope_bytes) <= MIB


@pytest.mark.parametrize("nest", (180, 300))
def test_a_refusal_names_the_least_the_run_takes_in_windows(_exp, nest):
    # Breakage: a run that held 2,406 MiB in windows was refused at 2,000 for "a floor of 6978986310 bytes".
    exp = _exp(nest=nest)
    with pytest.raises(st.StreamingRefused) as refused:
        _decide(exp, 1.5, mode="auto")
    least = int(re.search(r"at least (\d+) bytes", str(refused.value)).group(1))
    assert "floor" not in str(refused.value) and refused.value.resource == "vram"
    beside = 1.5 * GIB - refused.value.budget_bytes           # what is kept free of a card
    assert any(row[-1].stream for row in _decide(exp, (least + beside) / GIB + 1e-6, mode="auto").decided)
    with pytest.raises(st.StreamingRefused, match=str(least)):
        _decide(exp, (least + beside - MIB) / GIB, mode="auto")


@pytest.mark.parametrize("gib", (6, 8, 10, 12))
def test_more_room_never_makes_the_run_slower(_exp, gib):
    exp = _exp(nest=300)
    ms = {}
    for size in (gib, gib + 1):
        tree = _decide(exp, size)
        ms[size] = 0.
        for steps, (*_, one) in zip((1, 3), tree.decided):
            column, window = nrp.ONE_BUFFER_MS if one.nbuffers == 1 else nrp.TWO_BUFFERS_MS
            wx, wy = one.detail["balanced_window"]
            ms[size] += steps * one.ntiles * (wx * wy * column + window)
    assert ms[gib + 1] <= ms[gib]


def test_windows_with_two_buffers_are_looked_at_too(_exp):
    # Breakage: the shapes of the windows were used up by the turn for one buffer, and no nested run ever got two.
    exp = _exp(nest=300)
    machine = ap.Machine(int(16 * GIB), 256 * GIB, device_profile=PROFILE)
    for node in st.cold_tree_admission_nodes(exp):
        for asked, found in ((None, {1, 2}), (1, {1}), (2, {2})):
            choice = st.StreamingOptions(mode="on", nbuffers=asked)
            layouts = nrp._layouts(_price(exp), node, choice, machine, 1)
            assert {one.nbuffers for one in layouts} == found
            fastest = {nb: min(one.ms for one in layouts if one.nbuffers == nb) for nb in found}
            assert len(found) == 1 or fastest[2] < fastest[1]
    assert [row[-1].nbuffers for row in _decide(exp, 16).decided] == [2, 2]


def test_windows_on_the_adaptive_clock_have_the_halo_their_map_factor_asks_for(_exp):
    # Breakage: 21 cells beside every tile where a step can read 24, and the run stops at the first such step.
    exp = _exp(nest=300)
    exp = replace(exp, projection=replace(exp.projection, ref_lat=65.0, truelat1=25.0, truelat2=25.0),
                  domains=tuple(replace(dc, run=replace(dc.run, use_adaptive_time_step=True)) for dc in exp.domains))
    tree = _decide(exp, 8)
    wider = 0
    for node, cfg, _, _, decision in tree.decided:
        need = st._halo_for(cfg, st._options_with_map_factor(st.StreamingOptions(mode="on"), node.state, cfg))
        assert "whole nested run" in decision.reason and decision.halo >= need
        wider += need > st._halo_for(cfg)
    assert wider


#: Suites of the wizard whose blocks were not all read by name, as switches over the listed one.
OTHERS = {
    "aerosol, older RRTMG": {"mp_physics": 28, "ra_rrtmg_variant": "rrtmg_legacy"},
    "YSU and Noah": {"bl_pbl_physics": 1, "sf_sfclay_physics": 91, "sf_surface_physics": 2, "num_soil_layers": 4},
    "Morrison and Kain-Fritsch": {"mp_physics": 10, "cu_physics": 1},
    "Grell-Freitas": {"cu_physics": 3},
    "WSM6 and Dudhia": {"mp_physics": 6, "ra_lw_physics": 0, "ra_sw_physics": 1},
}


def _with(exp, suite):
    return replace(exp, domains=tuple(replace(dc, run=replace(dc.run, **suite)) for dc in exp.domains))


@pytest.mark.parametrize("nbuffers", (1, 2))
@pytest.mark.parametrize("suite", OTHERS)
def test_the_windows_of_every_suite_cost_what_a_main_domain_alone_costs(_exp, suite, nbuffers):
    # Breakage: only one suite of the wizard had this price. The others kept 2.50 GiB for a process and 2.74 GiB for a
    # radiation call, and a nest of 300 x 300 in 154 x 156 was refused on 8 GB. A row left out here (the heap and the
    # stack of Grell-Freitas hold 393 MiB) would let a run start that ends without memory.
    exp = _with(_exp(), OTHERS[suite])
    alone = replace(exp, domains=(exp.root,))
    price = _price(alone)
    assert price.applies(exp.root)
    layout = Layout(0., *price.domain(exp.root, (154, 96), nbuffers), nbuffers=nbuffers, shape=(1,))
    assert abs(price.peak([layout], None) - price.terms(exp.root, (154, 96), nbuffers)["vram_bytes"]
               - held_bytes(price.model(exp.root), price.workspace, nbuffers)
               - nrp.GRAPHS_BYTES * (nbuffers - 1)) <= MIB


@pytest.mark.parametrize("beside", (False, True))
def test_the_workspace_of_the_column_schemes_counts_once(_exp, beside):
    # Breakage: Grell-Freitas works on both domains in one workspace, one after the other. Counted for each, the main
    # domain got nine windows on 10 GB and the nest six, where two and eight run.
    exp = _with(_exp(), OTHERS["Grell-Freitas"])
    price = _price(exp)
    chosen = [Layout(0., *price.domain(dc, window, 1), shape=(1,))
              for dc, window in zip(exp.domains, ((154, 96), (180, 108)))]
    assert min(one.columns for one in chosen) > 500 * MIB
    if beside:                      # the envelope of a domain in one piece has a workspace of its own already
        chosen[0] = Layout(0.)
        given = price._columns_in_one_piece(frozenset({1}))
        assert given > 500 * MIB
        extra = price.once + chosen[1].stays + chosen[1].call + max(0, chosen[1].columns - given)
        assert price.peak(chosen, lambda ids: (7 * GIB, 0, price.outside(chosen))) == 7 * GIB + held_bytes(
            price.model(exp.domains[0]), extra, 1)
    else:
        used = price.once + sum(one.stays for one in chosen) + max(one.call for one in chosen)
        assert price.peak(chosen, None) == price.outside(chosen) + held_bytes(
            price.model(exp.root), used + max(one.columns for one in chosen), 1)


@pytest.mark.parametrize("suite", [name for name in OTHERS if name != "Grell-Freitas"])
def test_a_nested_run_of_another_suite_is_not_refused_on_8_gib(_exp, suite):
    tree = _decide(_with(_exp(nest=300), OTHERS[suite]), 8, "auto")
    assert tree is None or tree.configured_mixed_envelope_bytes <= 8 * GIB


def test_windows_the_user_fixed_and_a_nest_that_moves_read_no_card(_exp, monkeypatch):
    # Breakage: the question was put after a card had been read, and a tiling the user fixed reads none.
    monkeypatch.setattr(ap.Machine, "detect", lambda *a, **k: pytest.fail("no card is read"))
    exp = _exp()
    fixed = st.StreamingOptions(mode="on", tile_nx=80, tile_ny=80, nbuffers=1)
    exp = replace(exp, tiles=st.StreamingOptions(), domains=(exp.root, replace(exp.domains[1], tiles=fixed)))
    assert st.cold_tree_streaming_decision(exp, st.cold_tree_admission_nodes(exp)).decided[1][-1].stream
    nodes = st.cold_tree_admission_nodes(exp)
    choices = [st.StreamingOptions(mode="on")] * 2
    assert nrp.asked(nodes, choices, exp, object()) and not nrp.asked(nodes, choices, exp, None)
    nodes[1]._streamed_reconstruction_required = True
    assert not nrp.asked(nodes, choices, exp, object())


def test_a_nested_run_gets_two_buffers_where_the_card_holds_them(_exp):
    # Breakage: the shapes of the windows were looked through once, for one buffer, and none was left for two: 154 x 156 with
    # 300 x 300 on 12 GiB ran with one buffer each, 279 ms a step where 181 fit.
    decided = _decide(_exp(nest=300), 12).decided
    assert [row[-1].nbuffers for row in decided] == [2, 2]
    small = _decide(_exp(nest=300), 6).decided
    assert min(row[-1].nbuffers for row in small) == 1


def test_the_search_takes_the_fastest_layouts_that_hold():
    ladders = [[Layout(1., 0, 0), Layout(4., 6, 1, shape=(2,)), Layout(9., 3, 1, shape=(4,))],
               [Layout(3., 0, 0), Layout(8., 7, 2, shape=(2,)), Layout(20., 2, 1, shape=(6,))]]
    room = {None: 10, (2,): 7, (4,): 3, (6,): 2}
    found = nrp._search(ladders, lambda chosen: sum(room[one.shape] for one in chosen) <= 14)
    assert sum(one.ms for one in found) == min(
        a.ms + b.ms for a in ladders[0] for b in ladders[1] if room[a.shape] + room[b.shape] <= 14)
    assert nrp._search(ladders, lambda chosen: False) is None


def test_a_run_just_too_large_for_one_piece_is_divided_here(_exp, monkeypatch):
    """THE BREAKAGE: a run 34 MiB too large in one piece was 313 MiB smaller by the sum of its parts, so this price said
    "whole" to a caller that had just refused it, and the older price cut the run into 3 and 20 windows."""
    real = nrp.NestedPrice.peak
    monkeypatch.setattr(nrp.NestedPrice, "peak", lambda self, chosen, whole_of: (
        0 if all(one.shape is None for one in chosen) else real(self, chosen, whole_of)))
    tree = _decide(_exp(nest=300), 8, "auto")
    assert any(d.stream for *_, d in tree.decided)
    assert all("whole nested run" in d.reason or "in one piece beside" in d.reason for *_, d in tree.decided)
