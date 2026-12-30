"""On a card: a whole domain's first state and the same domain's in a store for tiles, word for word."""
import numpy as np
import pytest

pytestmark = pytest.mark.gpu


@pytest.mark.parametrize("cells", [None, 700])
@pytest.mark.parametrize("mp", [8, 10, 11, 28, 29, 38, 40, 50, 51, 52, 53, 55, 900])
def test_every_field_of_the_start_is_the_same_word(monkeypatch, mp, cells):
    """THE BREAKAGE THIS PREVENTS (3.1.2): the whole domain's first ice, rain and droplet numbers came from the card and
    those of the same domain in tiles from the processors, up to 8e-6 of a number apart, and the forecasts parted."""
    cp = pytest.importorskip("cupy")
    from gpuwm.core.model import _nest_start_backends
    from gpuwm.ingest import closure_device, handover_numbers, real
    from test_real_init import _analyzed_hrrr_real_init
    monkeypatch.setattr(real, "validate_run_preparation", lambda cfg: None)
    if cells is not None:                       # a store that goes up in pieces, cut within a level and between levels
        monkeypatch.setattr(closure_device, "COLD_START_CHUNK_CELLS", cells)
        in_one = handover_numbers.close_numbers_on_card
        monkeypatch.setattr(handover_numbers, "close_numbers_on_card",
                            lambda *args, **options: in_one(*args, cells=cells, **options))
    land = (np.arange(40 * 37).reshape(40, 37) % 3 > 0).astype(np.float32)
    kept = {"mp28_aerosol_source": "synthetic"} if mp in (28, 29, 38) else {}

    def start(place):
        result = _analyzed_hrrr_real_init(mp, state_backend=place, shape=(40, 37), landmask=land, **kept)[0]
        return (result.hydrometeor_initialization.get("cold_start_moment_closure"),
                {name: value.get() if isinstance(value, cp.ndarray) else value for name, value in vars(result.state).items()
                 if isinstance(value, (np.ndarray, cp.ndarray))})
    (told, whole), (told_in_tiles, tiles) = start("cuda"), start(_nest_start_backends(None, split=True)["state_backend"])
    assert set(whole) == set(tiles) and any(name in whole and whole[name].any() for name in ("ni", "nr"))
    off = {name: int(np.count_nonzero(value != tiles[name])) for name, value in whole.items()}
    assert not {name: count for name, count in off.items() if count}
    assert told == told_in_tiles
