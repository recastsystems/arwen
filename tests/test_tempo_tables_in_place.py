"""The state TEMPO starts from is turned to binary32 in Rust and its constants are set where they lie."""
import numpy as np
import pytest

from gpuwm.core import tempo_fast, tempo_runtime

LAYOUT = (("pi", 1), ("tnccn", 400003), ("small", 5), ("held", 3))


def _state():
    rng = np.random.default_rng(3)
    size = sum(n for _, n in LAYOUT)
    blob = rng.normal(size=size) * 10.0 ** rng.uniform(-46, 37, size)
    blob[:4] = np.pi, -0.0, 1e-310, -1e-42
    return blob


def test_the_tables_are_the_words_numpy_makes():
    blob = _state()
    out = tempo_fast.float_blob(blob, LAYOUT)
    assert out.dtype == np.float32 and out.tobytes() == blob.astype(np.float32).tobytes()


def test_a_value_binary32_cannot_hold_is_named_and_a_stored_infinity_is_not():
    blob = _state()
    blob[-1], blob[-7] = np.inf, np.nan  # in "held" and in "small": TEMPO's own
    assert np.isinf(tempo_fast.float_blob(blob, LAYOUT)[-1])
    blob[-2], blob[77] = 1e39, -1e200
    with pytest.raises(ValueError, match="overflow binary32 in tnccn, held$"):
        tempo_fast.float_blob(blob, LAYOUT)


def test_the_constants_are_set_in_the_state_itself():
    layout = (("rdry", 1), ("rv", 1), ("roverrv", 1), ("table", 4))
    blob = np.array([287.0, 461.0, 0.622, 1.0, 2.0, 3.0, 4.0])
    copy = tempo_runtime.with_v325_parameters(blob, layout)
    assert blob[2] == 0.622 and copy[2] == 287.0 / 461.0
    assert tempo_runtime._set_v325_parameters(blob, layout) is blob and blob.tobytes() == copy.tobytes()
