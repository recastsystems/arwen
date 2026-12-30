"""A WRF hurricane namelist's moving nests become ArWen's own.

Named breakage: every namelist with a specified move or a vortex-following
key was refused with a paragraph about interpolation tables.
"""
import tomllib
from copy import deepcopy
from datetime import timedelta

import pytest

from gpuwm.experiment import build_experiment
from gpuwm.namelist_contract import _base_pair
from gpuwm.namelist_import import import_parsed_namelists


def nested(domains, **moving):
    """The contract's one-domain pair with ``domains - 1`` nests in a chain."""
    wps, inp = _base_pair()
    geo, dm = wps["geogrid"], inp["domains"]
    wps["share"]["max_dom"] = dm["max_dom"] = [domains]
    size = [181, 91, 91][:domains]
    chain = dict(parent_id=[1, 1, 2], parent_grid_ratio=[1, 3, 3],
                 i_parent_start=[1, 60, 30], j_parent_start=[1, 60, 30],
                 e_we=size, e_sn=size)
    for key, column in chain.items():
        geo[key] = column[:domains]
        dm[key] = ([0] + column[1:domains]) if key == "parent_id" else column[:domains]
    dm.update(grid_id=[1, 2, 3][:domains], parent_time_step_ratio=[1, 3, 3][:domains],
              time_step=[60], dx=[12000.0], dy=[12000.0])
    geo.update(dx=[12000.0], dy=[12000.0])
    dm["e_vert"] = [dm["e_vert"][0]] * domains
    for section in inp.values():
        for key, column in section.items():
            if section is not dm and len(column) == 1 and key in (
                    "mp_physics", "ra_lw_physics", "ra_sw_physics", "radt",
                    "sf_sfclay_physics", "sf_surface_physics", "bl_pbl_physics",
                    "cu_physics", "history_interval"):
                section[key] = column * domains
    inp["bdy_control"].update(specified=[True] + [False] * (domains - 1),
                              nested=[False] + [True] * (domains - 1))
    dm.update({key: value if isinstance(value, list) else [value]
               for key, value in moving.items()})
    return wps, inp


def imported(domains, **moving):
    wps, inp = nested(domains, **moving)
    text, report = import_parsed_namelists(
        wps, inp, wps_path="namelist.wps", input_path="namelist.input")
    return build_experiment(tomllib.loads(text), source="moving").relocation, report


def test_a_list_of_moves_becomes_the_same_list():
    relocation, report = imported(
        2, num_moves=4, move_id=[2, 2, 2, 2], move_interval=[10, 30, 30, 99999],
        move_cd_x=[1, 1, 1, 1], move_cd_y=[0, -1, 0, 0])
    assert relocation.enabled and relocation.grid_id == 2 and relocation.follow is None
    assert [(m.at_seconds, m.di_parent_cells, m.dj_parent_cells)
            for m in relocation.moves] == [(600.0, 1, 0), (1800.0, 2, -1)]
    assert "1 of the 4 moves fall after the end" in report.warnings[0]
    assert "[[relocation.move]]" in {r.key: r.fixed_value for r in report.fixed}["num_moves"]


def test_vortex_following_becomes_the_pressure_tracker():
    relocation, report = imported(
        2, vortex_interval=[15, 15], max_vortex_speed=[40, 40],
        corral_dist=[8, 8], track_level=70000)
    follow = relocation.follow
    assert (relocation.grid_id, relocation.cadence_seconds,
            relocation.reach_speed_m_s) == (2, 900.0, 40.0)
    assert (follow.field, follow.level_hpa, follow.radius_km) == ("pressure", (700.0,), 100.0)
    # 40 m/s for 15 minutes is three 12 km cells.
    assert (follow.min_shift_cells, follow.max_shift_cells) == (1, 3)
    became = {r.key: str(r.fixed_value) for r in report.fixed}
    assert {"vortex_interval", "max_vortex_speed", "track_level"} <= set(became)
    assert "corral_dist" in {r.key for r in report.dropped}


def test_a_zero_time_to_move_is_followed_not_called_unused():
    relocation, report = imported(
        2, vortex_interval=[15, 15], max_vortex_speed=[40, 40],
        track_level=70000, time_to_move=[0.0, 0.0])
    assert relocation.enabled and relocation.follow is not None
    assert "time_to_move" not in {r.key for r in report.dropped}
    assert "from the start" in {r.key: str(r.fixed_value) for r in report.fixed}["time_to_move"]


def test_the_middle_grid_slides_for_the_inner_one():
    relocation, _ = imported(3, vortex_interval=[15, 15, 15], corral_dist=[8, 8, 8])
    assert relocation.grid_id == 3
    # d03 covers 30 of d02's 90 cells: 30 to spare each side, 8 of them kept.
    assert (relocation.containment.grid_id, relocation.containment.deadband_cells) == (2, 22)


@pytest.mark.parametrize("domains,moving", [
    (2, dict(num_moves=0)), (2, dict(num_moves=2)), (2, dict(corral_dist=[8, 8])),
    (1, dict(vortex_interval=15))])
def test_keys_that_move_nothing_are_noted(domains, moving):
    relocation, report = imported(domains, **moving)
    assert not relocation.enabled
    assert set(moving) <= {r.key for r in report.dropped}


def siblings(**moving):
    """Two nests side by side in d01, as a hurricane namelist's pair often is."""
    wps, inp = nested(3, **moving)
    for table in (wps["geogrid"], inp["domains"]):
        table["parent_id"] = [table["parent_id"][0], 1, 1]
        table["i_parent_start"] = [1, 60, 110]
        table["j_parent_start"] = [1, 60, 110]
    inp["domains"]["parent_time_step_ratio"] = [1, 3, 3]
    return wps, inp


@pytest.mark.parametrize("layout", ["siblings", "chain"])
def test_a_list_that_moves_two_nests_moves_each_on_its_own_rows(layout):
    """Named breakage: a move list that moves two nests was refused ("one
    nest can follow a list of moves here").  Each nest now takes its own
    rows, ``moves = [...]`` on its own [[domain]]."""
    moving = dict(num_moves=4, move_id=[2, 3, 2, 3], move_interval=[10, 20, 30, 40],
                  move_cd_x=[1, -1, 1, 0], move_cd_y=[0, 1, -1, 1])
    wps, inp = siblings(**moving) if layout == "siblings" else nested(3, **moving)
    text, report = import_parsed_namelists(
        wps, inp, wps_path="namelist.wps", input_path="namelist.input")
    exp = build_experiment(tomllib.loads(text), source="moving")
    assert not exp.relocation.enabled
    rows = {int(dc.grid_id): [(m.at_seconds, m.di_parent_cells, m.dj_parent_cells)
                              for m in dc.follow.moves]
            for dc in exp.domains if dc.follow is not None}
    assert rows == {2: [(600.0, 1, 0), (1800.0, 1, -1)],
                    3: [(1200.0, -1, 1), (2400.0, 0, 1)]}
    assert all(dc.follow.tracker is None for dc in exp.domains[1:])
    said = {r.key: str(r.fixed_value) for r in report.fixed}["move_id"]
    assert "2 move(s) of d02" in said and "2 move(s) of d03" in said
    # A nest on a list watches no storm: no window on its parent.
    from gpuwm.core.uh_diag import declared_follower_slots
    assert declared_follower_slots(exp.domains) == {}
    from gpuwm.core.nest_reach import follow_source
    assert follow_source(exp, 3)["kind"] == "itinerary"


def _domain_moves_experiment(extra, *, grid=2):
    wps, inp = siblings()
    text, _ = import_parsed_namelists(
        wps, inp, wps_path="namelist.wps", input_path="namelist.input")
    raw = tomllib.loads(text)
    raw["domain"][grid - 1].update(extra)
    return build_experiment(raw, source="moving")


@pytest.mark.parametrize("extra,grid,match", [
    (dict(moves=[{"at_seconds": 600.0, "di_parent_cells": 1}],
          follow={"field": "uh", "cadence_seconds": 600.0}), 2, "not both"),
    (dict(moves=[{"at_seconds": 600.0, "di_parent_cells": 1}]), 1, "only a child"),
    (dict(moves=[{"at_seconds": 1200.0}, {"at_seconds": 600.0}]), 2, "strictly increasing"),
    (dict(moves=[{"at_seconds": 600.0, "dk": 1}]), 2, "dk"),
    (dict(moves=[]), 2, "non-empty"),
])
def test_a_nests_own_moves_are_refused_by_name_when_they_cannot_run(extra, grid, match):
    with pytest.raises(ValueError, match=match):
        _domain_moves_experiment(extra, grid=grid)


def test_a_nests_own_move_inside_a_root_step_is_taken_at_the_end_of_it(capsys):
    exp = _domain_moves_experiment(dict(moves=[{"at_seconds": 650.0, "di_parent_cells": 1}]))
    assert exp.domain(2).follow.moves[0].at_seconds == 650.0
    step = float(exp.dt_exact(1))
    assert f"the nest moves at the next one, {-(-650.0 // step) * step:g} s" in capsys.readouterr().err


def test_a_nest_on_its_own_moves_loads_beside_one_that_writes_its_track():
    wps, inp = siblings()
    text, _ = import_parsed_namelists(
        wps, inp, wps_path="namelist.wps", input_path="namelist.input")
    raw = tomllib.loads(text)
    raw["domain"][0]["history_interval_s"] = 600.0
    raw["domain"][1]["moves"] = [{"at_seconds": 650.0, "di_parent_cells": 1}]
    raw["domain"][2]["follow"] = dict(
        field="uh", threshold=50.0, fallback_threshold=25.0, search_margin_cells=4,
        min_shift_cells=1, max_shift_cells=2, cooldown_seconds=600.0,
        cadence_seconds=600.0, track={"path": "track-3.csv"})
    exp = build_experiment(raw, source="moving")
    assert exp.domain(2).follow.moves and exp.domain(3).follow.track.path == "track-3.csv"


@pytest.mark.parametrize("own_list", [True, False])
def test_a_move_before_its_nest_starts_is_refused_and_one_at_the_start_is_not(own_list):
    """The run passed over such a row without a word, and the nest stood that
    many cells from where the list put it for the rest of the forecast."""
    def built(at_seconds):
        wps, inp = siblings()
        text, _ = import_parsed_namelists(
            wps, inp, wps_path="namelist.wps", input_path="namelist.input")
        raw = tomllib.loads(text)
        nest = raw["domain"][1]
        nest["start_time"] = raw["experiment"]["start_time"] + timedelta(seconds=1800)
        rows = [{"at_seconds": at_seconds, "di_parent_cells": 2}]
        if own_list:
            nest["moves"] = rows
        else:
            raw["relocation"] = {"enabled": True, "grid_id": 2, "move": rows}
        return build_experiment(raw, source="moving")

    with pytest.raises(ValueError, match="at_seconds = 600.0 comes before d02 starts, 1800 s into"):
        built(600.0)
    exp = built(1800.0)
    assert (exp.domains[1].follow if own_list else exp.relocation).moves[0].at_seconds == 1800.0


FOLLOW = dict(field="reflectivity", threshold=40.0, search_margin_cells=6, min_shift_cells=1,
              max_shift_cells=3, cooldown_seconds=3600.0, cadence_seconds=3600.0)


def test_a_storm_following_nest_keeps_the_identity_it_had():
    """Breakage this prevents: a nest that follows a storm has no list of
    moves, and an empty one in its document refused every checkpoint and
    preparation 3.1.1 made with such a nest.  A list of moves binds."""
    from gpuwm.core.model import restart_identity_payload
    from gpuwm.experiment import domain_config_document

    exp = _domain_moves_experiment(dict(follow=dict(FOLLOW)))
    nest = exp.domains[1]
    # The keys 3.1.1 wrote into a preparation and a checkpoint.
    assert set(domain_config_document(nest)["follow"]) == {
        "tracker", "cadence_seconds", "max_move_parent_cells",
        "min_overlap_fraction", "track", "reach_speed_m_s"}
    assert "moves" not in restart_identity_payload(exp)["domains"][1]["follow"]

    def identity(cells):
        listed = _domain_moves_experiment(dict(
            moves=[{"at_seconds": 600.0, "di_parent_cells": cells}]))
        return restart_identity_payload(listed)["domains"][1]["follow"]

    assert identity(1)["moves"] != identity(2)["moves"]
