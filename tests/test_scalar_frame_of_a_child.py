"""The frame of the joined scalar transport has a row for each scalar a boundary table forces, and no more than sixteen."""
import dataclasses
from types import SimpleNamespace

import pytest

from gpuwm.core import moist, scalar_pack
from gpuwm.core.arwen_plus import SCALAR_FRAMES
from gpuwm.core.fast_sbm_contract import BIN_SPECIES
from tilestream.ranks_gate import config

BULK = ("qv", "qc", "qr", "qi", "qs", "qg", "nc", "nr", "ni", "ns", "ng")
DRY = ("u", "v", "theta", "phi", "mu")


def _domain(forced):
    cfg = dataclasses.replace(config(nx=45, ny=37, nz=12), mp_physics=30, use_theta_m=0, h_sca_adv_order=5, h_mom_adv_order=5,
                              moist_adv_opt=1, scalar_adv_opt=1)

    class State(SimpleNamespace):
        __hash__ = object.__hash__

    state = State(**dict.fromkeys(("fast_sbm_bins", *BULK, *BIN_SPECIES), True))
    state._lateral_boundary_device = SimpleNamespace(intervals=(SimpleNamespace(fields=dict.fromkeys((*DRY, *forced))),))
    return state, cfg


def test_a_main_domain_moves_its_bins_in_the_joined_launches():
    state, cfg = _domain(("qv",))
    species = scalar_pack._species(state, cfg)
    assert {name for name, _, _ in species} >= {"qv", *BIN_SPECIES} and len(species) > SCALAR_FRAMES


def test_a_child_whose_table_has_the_bins_takes_a_launch_for_each_scalar(capsys):
    """THE BREAKAGE THIS PREVENTS (30 Dec 2026): 154 forced scalars and sixteen rows stopped a one-way child in its first step."""
    from gpuwm.core import regional_speed
    regional_speed._SLOW_PATHS.clear()
    state, cfg = _domain((*BULK, *BIN_SPECIES))
    assert scalar_pack._species(state, cfg) is None and scalar_pack._species(state, cfg) is None
    forced = scalar_pack._forced(cfg, moist.moist_species(state), scalar_pack._table(state))[0]
    assert len(forced) > SCALAR_FRAMES and set(BIN_SPECIES) <= set(forced)
    said = capsys.readouterr().err
    assert said.count("ordinary kernel") == 1 and f"forces {len(forced)} scalars" in said


def test_a_table_that_gains_the_bins_later_is_asked_again():
    state, cfg = _domain(("qv",))
    assert scalar_pack._species(state, cfg)
    state._lateral_boundary_device = _domain((*BULK, *BIN_SPECIES))[0]._lateral_boundary_device
    assert scalar_pack._species(state, cfg) is None


def test_a_frame_with_too_few_rows_is_refused_before_the_first_step(monkeypatch):
    state, cfg = _domain((*BULK, *BIN_SPECIES))
    scalar_pack.check_frame(state, cfg)                     # it takes a launch for each scalar: nothing to refuse
    scalar_pack.check_frame(*_domain(("qv",)))              # and a main domain has a row for what is forced
    everything = [(name, True, 1) for name in moist.moist_species(state)]
    monkeypatch.setattr(scalar_pack, "_find_species", lambda state, cfg, say=None: everything)
    with pytest.raises(ValueError, match="forces [0-9]+ scalars.*has 16 rows. Nothing was computed"):
        scalar_pack.check_frame(state, cfg)
