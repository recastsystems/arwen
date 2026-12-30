"""An offline child's field work outside the kernels is the preparation library's, word for word what NumPy gave.

The NumPy written here is the form the calls replaced (one core, in the program that starts the others).
"""
import numpy as np
import pytest

from gpuwm import offline_child as child
from gpuwm.core.nest_interp import containing_donor_index
from gpuwm.core.noahmp_libm import log1pf_array

single = np.float32
NZ, NY, NX = 7, 40, 53


@pytest.fixture
def words():
    return np.random.default_rng(11)


def _same(found, wanted):
    wanted = np.asarray(wanted)
    assert (found.shape, found.dtype) == (wanted.shape, wanted.dtype) and found.tobytes() == wanted.tobytes()


def _column(words):
    phi = np.arange(NZ + 1)[:, None, None] * 9000.0 + words.uniform(0, 900, (NZ + 1, NY, NX))
    coeffs = {"c3f": np.linspace(1, 0, NZ + 1), "c4f": np.linspace(0, 40, NZ + 1), "c3h": np.linspace(.95, .05, NZ),
              "c4h": words.uniform(0, 40, NZ), "c1h": np.linspace(1, .1, NZ), "c2h": words.uniform(0, 40, NZ)}
    return phi, words.uniform(6e4, 1e5, (NY, NX)).astype(single), coeffs, np.linspace(1, 0, NZ + 1)


def test_the_parents_inverse_density(words):
    phi, mu, coeffs, znw = _column(words)
    c = {name: value.astype(single)[:, None, None] for name, value in coeffs.items()}
    dphi, top = phi.astype(single)[1:] - phi.astype(single)[:-1], single(5000)
    ratio = (((c["c3f"][:-1] - c["c3f"][1:]) * mu + (c["c4f"][:-1] - c["c4f"][1:]))
             / (c["c3f"][1:] * mu + c["c4f"][1:] + top))
    _same(child._parent_alt(phi, mu, coeffs, znw, p_top=5000.0, hypsometric_opt=2),
          dphi / (c["c3h"] * mu + c["c4h"] + top) / log1pf_array(ratio))
    eta = znw.astype(single)
    _same(child._parent_alt(phi, mu, coeffs, znw, p_top=5000.0, hypsometric_opt=1),
          -dphi * (single(1) / (eta[1:] - eta[:-1]))[:, None, None] / (c["c1h"] * mu + c["c2h"]))
    for bad in (np.nan, -1e7):
        broken = phi.copy()
        broken[3, 5, 6] = bad
        with pytest.raises(child.OfflineChildContractError, match="positive finite parent"):
            child._parent_alt(broken, mu, coeffs, znw, p_top=5000.0, hypsometric_opt=2)


def test_the_parents_tiles_go_back_into_their_categories(words, tmp_path):
    weights = words.uniform(0, 1, (4, NY, NX)).astype(single)
    index = words.integers(1, 22, weights.shape).astype(np.int32)
    index[2] = index[0]                     # one category named by two tiles
    wanted = np.zeros((24, NY, NX), single)
    y, x = np.indices((NY, NX))
    for tile in range(4):
        wanted[index[tile] - 1, y, x] += weights[tile]

    def file(weights, index):
        np.savez(tmp_path / "r.npz", **{"fields/landusef2": weights, "fields/mosaic_cat_index": index})
        return tmp_path / "r.npz"

    _same(child._parent_tiles_as_landusef(file(weights, index), num_land_cat=24), wanted)
    for field, value in (("weights", np.nan), ("weights", -1e-9), ("index", 0), ("index", 25)):
        one = {"weights": weights.copy(), "index": index.copy()}
        one[field][1, 3, 4] = value
        with pytest.raises(child.OfflineChildContractError, match="invalid Noah mosaic"):
            child._parent_tiles_as_landusef(file(**one), num_land_cat=24)


def test_a_donor_copy_takes_the_cell_the_column_falls_in(words):
    ci, cj = containing_donor_index(30, 3, 9), containing_donor_index(24, 3, 17)
    volume = words.normal(size=(3, NY, NX)).astype(single)
    for field in (volume, volume[0], volume[0] > 0, volume[0].astype(np.float64), volume[0].astype(np.int32)):
        _same(child._donor_copy(field, ci=ci, cj=cj), field[..., cj[:, None], ci[None, :]])


def test_the_small_checks(words):
    for field in ([1, 2, 3], [1, 2.5, 3], [1, np.nan, 3], [-0.0, 1e9, 4]):
        field = np.asarray(field, single)
        assert child._whole_numbers(field) is np.array_equal(field, np.rint(field))
    field = words.normal(size=(NZ, NY, NX)).astype(single)
    assert child._greatest_magnitude(field) == float(abs(field).max())
