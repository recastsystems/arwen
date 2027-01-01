"""The sea-ice model of a nest that is built in parts: at a move in tiles, and at a birth over several cards.

The model runs in a domain that has ice on the sea anywhere.  A nest with ice in some of its parts only was refused.
"""
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.ocean import seaice
from conftest import requires_cupy


def test_a_nest_with_ice_in_some_parts_is_built_with_the_model_in_every_part():
    asked = []

    @seaice.built_in_parts
    def build(ice, *, store):
        """As the builders do: the first part makes the store, each one after it is held against it."""
        asked.append(seaice.CHECKPOINT_ICE.get())
        parts = [{"fields/ice_volume"} if there or seaice.CHECKPOINT_ICE.get() else set() for there in ice]
        for index, part in enumerate(parts):
            seaice.same_in_every_part(parts[0], part, f"part {index}")
        return store, parts[0]

    assert build((False, True), store=5) == (5, {"fields/ice_volume"}) and asked == [None, True]
    assert build((True, False), store=5) == (5, {"fields/ice_volume"}) and asked == [None, True] * 2
    assert build((False, False), store=5) == (5, set()) and asked == [None, True] * 2 + [None]
    assert build((True, True), store=5) == (5, {"fields/ice_volume"}) and asked[-1] is None


def test_the_builders_of_nests_in_parts_ask_for_it():
    from gpuwm.ingest import ranked_spawn, reconstruction_store
    ice = {"fields/ice_volume": np.zeros((2, 2), np.float32)}
    with pytest.raises(seaice.PartsDiffer):
        ranked_spawn._scatter_birth({}, ice, None, None, 1)
    for build in (ranked_spawn.materialize_ranked_spawn, reconstruction_store.store_from_reconstruction):
        assert build.__wrapped__.__name__ == build.__name__


def _behind_a_filter(monkeypatch, *, ran):
    """The surface fields of a domain before and behind a digital filter, the model on at the start or not (``ran``).

    Ice comes in the filter where there was none, or goes where there was some.
    """
    from gpuwm.core.dfi_model import DfiPhysicsInitialization

    def started(ice):
        fields = {"tsk": np.full((2, 3), 272, np.float32), "lakemask": np.zeros((2, 3), np.float32), "xice": ice}
        seaice.initialize(fields, cfg)
        return SimpleNamespace(fields=fields)

    monkeypatch.setitem(sys.modules, "cupy", np)
    monkeypatch.setattr(seaice, "validate", lambda cfg: None)
    monkeypatch.setattr(seaice, "_launch", lambda *args, **kwargs: None)
    monkeypatch.setattr("gpuwm.core.noah_fractional_seaice.prescribed", lambda cfg: False)
    monkeypatch.setattr("gpuwm.core.dycore.update_diagnostics", lambda state, opt: None)
    monkeypatch.setattr("gpuwm.core.physics.initialize_physics", lambda state, cfg, **inputs: started(inputs["xice"]))
    cfg = SimpleNamespace(seaice_prognostic=True, sf_surface_physics=4, seaice_initial_thickness=1.0, rdlai2d=False,
                          hypsometric_opt=2)
    here = np.zeros((2, 3), np.float32)
    here[0, 1] = ran
    driver = started(here)
    assert ("ice_volume" in driver.fields) is ran
    state = SimpleNamespace(physics=driver, **{name: np.zeros(1) for name in ("phb", "pb", "alb", "mub2d", "thb", "dphb_resid")})
    factory = DfiPhysicsInitialization(state, {"xice": 0.0})
    before = dict(driver.fields)
    driver.fields["xice"][0, 1] = not ran
    for start in (-300, 0):                                 # the forward pass, then the forecast
        state.physics = factory.reinitialize(cfg, epoch=start)
    assert seaice.CHECKPOINT_ICE.get() is None
    return before, state.physics.fields


@requires_cupy
@pytest.mark.parametrize("ran", [False, True])
def test_the_model_stays_on_or_off_behind_a_digital_filter(ran, monkeypatch):
    """A two-way nest gives its outer domain the ice of its frozen lakes, also where the outer domain has land.

    The filter starts the physics again and took it for ice on the sea.
    """
    before, behind = _behind_a_filter(monkeypatch, ran=ran)
    assert ("ice_volume" in behind) is ran and set(behind) == set(before)


def test_a_checkpoint_of_an_older_version_with_the_model_switched_on_by_its_filter_says_so():
    """It said 18 field names."""
    extra, filtered = set(seaice.COLD_SEEDED), {"dfi_opt": 3}
    said = seaice.filtered_checkpoint_refusal(set(), extra, filtered)
    assert "sea ice on land cells, from the frozen lakes of its nest" in said and "Start the run again" in said
    for missing, more, config in (({"lai"}, extra, filtered), (set(), extra | {"lai"}, filtered), (set(), extra, {}),
                                  (set(), set(), filtered)):
        assert seaice.filtered_checkpoint_refusal(missing, more, config) is None
