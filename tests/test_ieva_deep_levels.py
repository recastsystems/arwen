"""The depth steps of the partly implicit vertical advection, and their memory per thread."""
import numpy as np
import pytest
from conftest import requires_gpu

from gpuwm.core import preflight


@pytest.mark.parametrize("nz,tier,frame", [(64, 65, 1040), (128, 129, 2064), (256, 257, 4112), (257, 513, 8208),
                                           (300, 513, 8208), (512, 513, 8208), (513, 769, 12304), (768, 769, 12304),
                                           (769, 1025, 16400), (1024, 1025, 16400)])
def test_the_implicit_vertical_solve_is_as_deep(nz, tier, frame):
    from gpuwm.core.ieva_constants import level_tier
    assert level_tier(nz) == tier and preflight.IEVA_TIER_FRAME.frame_bytes(tier) == frame


def test_the_implicit_vertical_solve_goes_as_deep_as_the_model():
    from gpuwm.physics_vertical_contract import ACOUSTIC_VERTICAL_LEVEL_BOUNDS
    from gpuwm.core.ieva_constants import level_tier
    deepest = ACOUSTIC_VERTICAL_LEVEL_BOUNDS[1]
    level_tier(deepest)
    with pytest.raises(ValueError, match=f"nz={deepest + 1} exceeds"):
        level_tier(deepest + 1)


HALF = ("rdnw", "rdn", "c1h", "c2h", "theta_old", "rth_t_explicit", "q_tend_explicit", "q_old", "u", "u0", "ru_t_explicit",
        "v", "v0", "rv_t_explicit")
FULL = ("c1f", "c2f", "w0", "php", "php0", "phb", "ww", "ww_m", "rph_t_explicit", "rw_t_explicit")


@requires_gpu
@pytest.mark.parametrize("flux_form", (True, False))
@pytest.mark.parametrize("levels", (512, 768, 1024))
def test_a_tall_column_solves_as_the_columns_it_is_made_of(levels, flux_form, tmp_path, monkeypatch):
    """WRF's fixture several times over itself, with no flux through the joints: every copy gets the words of the
    fixture alone, which runs in the shipped 65-level arrays."""
    import cupy as cp
    from gpuwm.core import ieva
    from test_zadvect_implicit import FIXTURE, _kernel_results
    # The column-mass estimate sums over the whole column; one mass for both.
    monkeypatch.setattr(ieva, "column_mass_new", lambda state, cfg, mut, mut_old, dt: mut_old.copy())
    with np.load(FIXTURE) as packed:
        data = {name: np.asarray(packed[name]) for name in packed.files}
    nz = int(str(data["meta"][2]))
    copies = levels // nz
    assert ieva.level_tier(nz) == 65 and ieva.level_tier(copies * nz) == ieva.level_tier(levels) and copies > 1

    def run(name, times):
        out = dict(data)
        for key in HALF:
            value = data[key].reshape(nz, -1)
            out[key] = np.concatenate([value] * times)
        for key in FULL:
            value = data[key].reshape(nz + 1, -1).copy()
            if key.startswith("ww"):
                value[[0, nz]] = 0
            out[key] = np.concatenate([value[:nz]] * times + [value[nz:]])
        out["meta"] = data["meta"].copy()
        out["meta"][2] = str(times * nz)
        np.savez(tmp_path / name, **out)
        got = _kernel_results(cp, flux_form=flux_form, fixture=tmp_path / name)
        return {key: got[key][0].reshape(got[key][1]) for key in ("wwI", "wwI_m", "ru_t", "rv_t", "rth_t", "q_tend")}

    one, tall = run("one.npz", 1), run("tall.npz", copies)
    for key, value in one.items():
        assert np.count_nonzero(value) > 0, key
        assert np.isfinite(tall[key]).all(), key
        for copy in range(copies):
            part = tall[key][copy * nz:(copy + 1) * nz]
            assert np.array_equal(part.view(np.uint32), value[:nz].view(np.uint32)), (key, copy)
