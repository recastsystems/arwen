"""The field work of a child made from an archived parent is done in the preparation library, word for word as NumPy did.

Breakage this prevents: a child's start walked whole parent fields in NumPy, one thread each, and read its surface
file's variables with a decoder start each; and a library formula that rounds elsewhere would change the child's words.
"""
import hashlib

import numpy as np
import pytest

import numpy_references as reference
from gpuwm import offline_child as oc
from gpuwm.io import npfiles

NZ, NY, NX = 7, 41, 53
RNG = np.random.default_rng(11)


def _same(ours, theirs):
    assert ours.dtype == theirs.dtype and ours.shape == theirs.shape
    assert np.ascontiguousarray(ours).tobytes() == np.ascontiguousarray(theirs).tobytes()


def _column():
    znw = np.linspace(1.0, 0.0, NZ + 1) ** 1.3
    c3f, c3h = znw, 0.5 * (znw[1:] + znw[:-1])
    coeffs = {"c3f": c3f, "c4f": 900.0 * znw * (1 - znw), "c3h": c3h, "c4h": 900.0 * c3h * (1 - c3h),
              "c1h": np.linspace(0.9, 1.1, NZ), "c2h": np.linspace(50.0, -40.0, NZ),
              "c1f": np.linspace(0.9, 1.1, NZ + 1), "c2f": np.linspace(50.0, -40.0, NZ + 1)}
    return znw, coeffs


def _raw():
    f32 = np.float32
    rise = np.cumsum(RNG.uniform(3000.0, 9000.0, (NZ + 1, NY, NX)), axis=0)
    raw = {"PHB": rise.astype(f32), "PH": RNG.normal(0, 30, rise.shape).astype(f32),
           "MUB": RNG.uniform(70000, 95000, (NY, NX)).astype(f32), "MU": RNG.normal(0, 400, (NY, NX)).astype(f32),
           "T": RNG.uniform(-10, 90, (NZ, NY, NX)).astype(f32), "P": RNG.normal(0, 300, (NZ, NY, NX)).astype(f32),
           "PB": RNG.uniform(6000, 1e5, (NZ, NY, NX)).astype(f32), "W": RNG.normal(size=rise.shape).astype(f32),
           "U": RNG.normal(0, 20, (NZ, NY, NX + 1)).astype(f32), "V": RNG.normal(0, 20, (NZ, NY + 1, NX)).astype(f32)}
    for name, shape in (("MAPFAC_M", (NY, NX)), ("MAPFAC_U", (NY, NX + 1)), ("MAPFAC_V", (NY + 1, NX))):
        raw[name] = RNG.uniform(0.95, 1.05, shape).astype(f32)
    raw["ZNW"] = _column()[0].astype(f32)
    return raw


@pytest.mark.parametrize("option", (1, 2))
def test_the_parents_inverse_density_has_numpys_words(option):
    raw, (znw, coeffs) = _raw(), _column()
    total = raw["PHB"].astype(np.float64) + raw["PH"].astype(np.float64)
    mass = raw["MUB"] + raw["MU"]
    theirs = reference.parent_alt(total, mass, coeffs, znw, p_top=5000.0, hypsometric_opt=option)
    assert theirs.min() > 0
    _same(oc._parent_alt(total, mass, coeffs, znw, p_top=5000.0, hypsometric_opt=option), theirs)
    donor = oc._parent_transition_donor(raw, {"qv": raw["T"], "qc": None}, coeffs, p_top=5000.0, hypsometric_opt=option,
                                        target_mp_physics=9)
    _same(donor["alt"], reference.parent_alt(total, mass, coeffs, raw["ZNW"], p_top=5000.0, hypsometric_opt=option))
    _same(donor["thb"], raw["T"] + np.float32(300.0))
    _same(donor["thp"], np.zeros_like(raw["T"]))
    _same(donor["p"], raw["P"] + raw["PB"])
    assert donor["qc"] is None and donor["nr"] is None


@pytest.mark.parametrize("bad", (np.nan, np.inf, "sunk"))
def test_a_parent_without_a_density_is_refused(bad):
    raw, (znw, coeffs) = _raw(), _column()
    total = raw["PHB"] + raw["PH"]
    total[3, 5, 7] = total[2, 5, 7] if bad == "sunk" else bad
    with pytest.raises(oc.OfflineChildContractError, match="requires a positive finite parent layer density"):
        oc._parent_alt(total, raw["MUB"], coeffs, znw, p_top=5000.0, hypsometric_opt=2)


def test_mosaic_tiles_go_back_into_their_categories(tmp_path):
    index = RNG.integers(1, 22, (3, NY, NX)).astype(np.int32)
    index[1, :20] = index[0, :20]                                  # a category a cell names twice
    weights = RNG.random((3, NY, NX), dtype=np.float32)
    path = tmp_path / "checkpoint.npz"

    def read(weights, index, count=21):
        npfiles.savez(path, **{"fields/landusef2": weights, "fields/mosaic_cat_index": index})
        return oc._parent_tiles_as_landusef(path, num_land_cat=count)

    for count, levels in ((21, 21), (40, 40), (0, int(index.max()))):
        _same(read(weights, index, count), reference.tiles_as_landusef(weights, index, levels))
    for bad_weight, bad_index in ((np.nan, None), (np.inf, None), (-0.5, None), (None, 0), (None, 22)):
        w, i = weights.copy(), index.copy()
        if bad_weight is not None:
            w[2, 4, 6] = bad_weight
        else:
            i[2, 4, 6] = bad_index
        with pytest.raises(oc.OfflineChildContractError, match="invalid Noah mosaic weights or categories"):
            read(w, i)
    with pytest.raises(oc.OfflineChildContractError, match="invalid Noah mosaic weights or categories"):
        read(weights, index[:2])


def test_the_ice_thickness_has_numpys_words():
    thickness = RNG.uniform(0, 3, (NY, NX)).astype(np.float32)
    ice = np.where(RNG.random((NY, NX)) > 0.5, RNG.random((NY, NX)), 0).astype(np.float32)
    thickness[3, 4] = 0.0

    def half(field):
        return 0.5 * (field[1:, 1:] + field[:-1, :-1])
    _same(oc.ice_thickness_on_child(thickness, ice, half), reference.ice_thickness_on_child(thickness, ice, half))


def test_donor_cells_and_whole_numbers():
    ci, cj = np.arange(30) // 3 + 4, np.arange(24) // 3 + 9
    for field in (RNG.random((5, NY, NX), dtype=np.float32), RNG.random((NY, NX)) > 0.5, RNG.random((NY, NX))):
        _same(oc._donor_copy(field, ci=ci, cj=cj), field[..., cj[:, None], ci[None, :]])
    whole = RNG.integers(-4, 40, (NY, NX)).astype(np.float32)
    assert oc._whole_numbers(whole)
    for bad in (2.5, np.nan):
        whole[-1, -1] = bad
        assert not oc._whole_numbers(whole)
    whole[-1, -1] = np.inf                                         # its own refusal names it
    assert oc._whole_numbers(whole)


def test_a_missing_value_is_named_by_its_first_cell():
    field = RNG.random((3, NY, NX), dtype=np.float32)
    oc._require_finite("file", "T", field, ("z", "y", "x"), remedy="mend it")
    field[1, 2, 3], field[1, 2, 5], field[2, 0, 0] = np.inf, np.nan, -np.inf
    with pytest.raises(oc.OfflineChildContractError) as error:
        oc._require_finite("file", "T", field, ("z", "y", "x"), remedy="mend it")
    assert str(error.value) == "file/T has 3 missing or non-finite values (first at z=1, y=2, x=3); mend it"
    with pytest.raises(oc.OfflineChildContractError, match=r"P_TOP has 1 missing or non-finite value \(first at the value\)"):
        oc._require_finite("file", "P_TOP", np.float32(np.nan), (), remedy="mend it")


def test_the_parent_is_coupled_with_numpys_words():
    raw, (_, coeffs) = _raw(), _column()
    scalars = {"qv": RNG.random((NZ, NY, NX), dtype=np.float32), "nr": RNG.uniform(0, 1e6, (NZ, NY, NX)).astype(np.float32)}
    ours, _, chm = oc._couple_parent(raw, scalars, coeffs, "cpu")
    mass = raw["MUB"] + raw["MU"]
    mux, muy = oc.mu_at_u_faces(mass), oc.mu_at_v_faces(mass)
    mux[:, 0], mux[:, -1], muy[0], muy[-1] = mass[:, 0], mass[:, -1], mass[0], mass[-1]
    theirs, weight = reference.couple_parent(raw, scalars, coeffs, mux, muy)
    assert sorted(ours) == sorted(theirs)
    for name in theirs:
        _same(ours[name], theirs[name])
    _same(chm, weight)
    for value in theirs.values():
        assert oc._greatest_magnitude(value) == float(abs(value).max())
    weight[1, 1, 1] = np.nan
    assert np.isnan(oc._greatest_magnitude(weight))


def test_a_surface_source_is_hashed_once(tmp_path, monkeypatch):
    from gpuwm import child_inputs
    path = tmp_path / "wrfout"
    path.write_bytes(b"frame" * 40000)
    said = hashlib.sha256(path.read_bytes()).hexdigest()
    assert oc._surface_file_sha256(path) == said                   # no count beside this command: the library's own
    monkeypatch.setattr(child_inputs, "_settled", lambda info: True)
    with child_inputs.input_reads():
        child_inputs.start_digest(path)
        monkeypatch.setattr(npfiles, "sha256_file", lambda path: pytest.fail("the file was hashed again"))
        assert oc._surface_file_sha256(path) == said


def test_the_surface_of_a_parent_is_decoded_in_one_run(tmp_path, monkeypatch):
    from datetime import datetime
    from gpuwm import netcdf_bridge
    from test_downscale_cli import _add_parent_surface
    from test_offline_child import _history
    path = tmp_path / "wrfout_d01_2025-12-22_12_00_00"
    _history(path, datetime(2025, 12, 22, 12), ny=18, nx=20)
    _add_parent_surface(path, ny=18, nx=20)
    runs, decode = [], netcdf_bridge.Dataset._decode
    monkeypatch.setattr(netcdf_bridge.Dataset, "_decode",
                        lambda self, name, **how: (runs.append(name), decode(self, name, **how))[1])
    place = oc.OfflineChildPlacement(parent_nx=20, parent_ny=18, child_nx=12, child_ny=9, parent_grid_ratio=3,
                                     i_parent_start=6, j_parent_start=6)
    from gpuwm.io import ncdata
    reads, read_many = [], ncdata.Dataset.read_many
    monkeypatch.setattr(ncdata.Dataset, "read_many",
                        lambda self, wanted, *how, **more: (reads.append(list(wanted)) if wanted else None,
                                                            read_many(self, wanted, *how, **more))[1])
    oc.derive_child_surface_from_parent(path, placement=place, num_soil_layers=4)
    # The library in this process reads it, in one go, and the helper program does not run.
    assert len(reads) == 1 and len(reads[0]) > 8 and not runs, (reads, runs)
    oc.read_child_surface_state(path, child_ny=18, child_nx=20, num_soil_layers=4)
    assert len(runs) == 1, runs
