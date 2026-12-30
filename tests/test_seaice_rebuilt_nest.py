"""The sea-ice model of a nest that is built in parts: at a move in tiles, and at a birth over several cards.

The model runs in a domain that has ice on the sea anywhere.  A nest with ice in some of its parts only was refused.
"""
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.ocean import seaice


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


@pytest.mark.parametrize("ran", [False, True])
@pytest.mark.parametrize("word", ["as-it-is", "as-before-the-filter"])
def test_the_model_behind_a_digital_filter(word, ran, monkeypatch):
    """A two-way nest gives its outer domain the ice of its frozen lakes, also where the outer domain has land.

    The filter starts the physics again and takes it for ice on the sea.  Kept as it is, unless the word says otherwise.
    """
    monkeypatch.setattr(seaice, "ICE_MODEL_AFTER_THE_FILTER", word)
    _, behind = _behind_a_filter(monkeypatch, ran=ran)
    assert ("ice_volume" in behind) is (ran if word == "as-before-the-filter" else not ran)


def test_an_unknown_word_for_the_model_behind_a_filter_is_refused(monkeypatch):
    monkeypatch.setattr(seaice, "ICE_MODEL_AFTER_THE_FILTER", "on")
    with pytest.raises(ValueError, match="ICE_MODEL_AFTER_THE_FILTER is 'on'"):
        _behind_a_filter(monkeypatch, ran=False)


def test_tiles_and_a_carry_on_say_that_the_filter_switched_the_model_on(monkeypatch):
    """They said "slab 0 produced carrier 'fields/ice_concentration_change' that slab 0 did not", and 18 field names."""
    from gpuwm.config import ConfigurationRefused
    monkeypatch.setattr(seaice, "ICE_MODEL_AFTER_THE_FILTER", "as-it-is")
    before, behind = _behind_a_filter(monkeypatch, ran=False)
    store = {f"fields/{name}": value for name, value in before.items()}
    with pytest.raises(ConfigurationRefused, match="gave d01 sea ice on land cells, from the frozen lakes of its nest.*"
                                                   "Run it whole.*dfi_opt = 0 or feedback = 0"):
        seaice.refuse_ice_from_the_filter(behind, store, 1)
    seaice.refuse_ice_from_the_filter(before, store, 1)
    seaice.refuse_ice_from_the_filter(behind, {f"fields/{name}": value for name, value in behind.items()}, 1)

    extra, filtered = set(behind) - set(before), {"dfi_opt": 3}
    assert extra == seaice.COLD_SEEDED
    said = seaice.filtered_checkpoint_refusal(set(), extra, filtered)
    assert "sea ice on land cells, from the frozen lakes of its nest" in said and "in one piece" in said
    for missing, more, config in (({"lai"}, extra, filtered), (set(), extra | {"lai"}, filtered), (set(), extra, {}),
                                  (set(), set(), filtered)):
        assert seaice.filtered_checkpoint_refusal(missing, more, config) is None
