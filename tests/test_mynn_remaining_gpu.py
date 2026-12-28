"""Tail blocks, a resolved updraft and the one-launch MYNN condensation fallback."""
import numpy as np
import pytest

from conftest import requires_gpu

pytestmark = [pytest.mark.gpu, requires_gpu]


def test_partial_block_and_updraft(monkeypatch):
    import cupy as cp
    from gpuwm import numerics
    import test_mynn_fast_columns_gpu as mynn
    from fast_form_columns import faults, nudge

    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setattr(numerics, "_mode", "fast")
    mynn._switch(monkeypatch, False, False)
    opts, dx = mynn.FORMS["wrf_461"], 3000.
    atmosphere, fields, lift = mynn.start(opts, dx)

    # Add one full row to the spun-up fields. The 128-thread kernels now
    # end on a half-block. Allow an intense resolved updraft in that row,
    # including columns whose turbulent surface heat flux is positive.
    def extend(a):
        return cp.concatenate((a, a[..., :1, :]), axis=-2)

    atmosphere = {name: extend(a) for name, a in atmosphere.items()}
    fields = {name: extend(a) for name, a in fields.items()}
    lift = extend(lift)
    lift[1:4, -1, :] = np.float32(3.)
    monkeypatch.setattr(mynn, "NY", mynn.NY + 1)
    assert (mynn.NX * mynn.NY) % 128 == 64
    assert bool(cp.any(fields["hfx"][-1] > 0))

    def run(perturb=False):
        inputs = [{name: a.copy() for name, a in source.items()} for source in (atmosphere, fields)]
        if perturb:
            rng = np.random.default_rng(11)
            for values in inputs:
                for array in values.values():
                    if array.dtype == np.float32:
                        nudge(array, rng)
        return mynn.call(*inputs, lift, opts, dx, 5)

    ordinary, moved = run(), run(True)
    mynn._switch(monkeypatch, True, False)
    fast = run()
    plumes = ordinary["maxmf"]
    assert (plumes > 0).mean() > 0.1 and (plumes < 0).mean() > 0.1
    assert ordinary["qke"].max() > 1 and (ordinary["hfx"] < 0).mean() > 0.2
    assert (fast["dtheta"] != ordinary["dtheta"]).any()
    said = faults(ordinary, fast, moved, shift=1e-5)
    assert not said, "; ".join(said)
    print(plumes.size, "columns", len(ordinary), "outputs")


def test_split_condensation_matches_single_launch(monkeypatch):
    import cupy as cp
    from gpuwm import numerics
    from gpuwm.core import mynn_pbl_gpu as gpu
    from test_mynn_pbl import _condensation_inputs, _condensation_oracle

    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.setenv("GPUWM_REGIONAL_FAST_LIBM", "1")
    monkeypatch.setattr(numerics, "_mode", "fast")
    _, fields = _condensation_oracle()
    inputs = {k: cp.asarray(v) for k, v in _condensation_inputs(fields).items()}
    get = gpu.mynn_pbl_kernel
    recorded = []

    def record(func, *args, **kwargs):
        kernel = get(func, *args, **kwargs)
        if func != "mynn_condensation_default_columns":
            return kernel

        def save(grid, block, operands):
            recorded.append((kernel, grid, block, operands))
            kernel(grid, block, operands)
        return save

    monkeypatch.setattr(gpu, "mynn_pbl_kernel", record)
    split = gpu.mynn_condensation_default_cuda(inputs)
    (kernel, grid, block, args), = recorded
    assert grid[1] == fields["dz"].shape[1] - 1 and grid[1] > 1
    names = ("qc_bl", "qi_bl", "cldfra", "vt", "vq", "sgm")
    # The single launch computes its own tropopause and height prefix.
    # Give it fresh, poisoned outputs and the same input addresses.
    outputs = tuple(cp.full_like(getattr(split, name), np.nan, order="F") for name in names)
    assert len(args) == 13 + len(outputs) + 2
    kernel((grid[0],), block, (*args[:13], *outputs, *args[-2:]))
    for name, single in zip(names, outputs):
        expected = cp.asnumpy(single)
        assert np.isfinite(expected).all(), name
        np.testing.assert_array_equal(expected.view(np.uint32), cp.asnumpy(getattr(split, name)).view(np.uint32),
                                      err_msg=name)
    print("condensation", sum(a.size for a in outputs), "equal words")


@pytest.mark.parametrize("extra_depths", [False, True])
def test_initial_and_split_boulac_lengths(monkeypatch, extra_depths):
    """Reach both constant-theta searches, and the serial lid in the five initialization iterations."""
    import cupy as cp
    from gpuwm import numerics
    from gpuwm.core import mynn_pbl_gpu as pbl
    from gpuwm.core.mynn_pbl import MYNN_INITIALIZE_OUTPUTS
    from test_mynn_boulac_down_sign import _mixlength_values
    from test_mynn_fast_columns_gpu import _switch
    from fast_form_columns import faults, nudge

    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setattr(numerics, "_mode", "fast")
    columns = _mixlength_values(ncol=65)
    theta = columns["theta"]
    # A one-kelvin step between two neutral layers. Each parcel spends
    # 3.27 of its 4.5 J/kg crossing the step, stopping on the plateau.
    columns["dz"][:2] = 100
    columns["zw"][:2] = 100 * np.arange(theta.shape[1] + 1)
    theta[:2] = 300
    theta[0, 3:] = 301
    columns["qke"][:2] = 9
    # In a neutral layer the rounded energy sum can still move when dz
    # changes. At the depth change the searches straddle 0.10545 J/kg,
    # returning to the parcel's starting theta with zero slope.
    theta[2:4] = 300
    theta[2, 2], theta[3, -3] = 300.043, 299.957
    columns["dz"][2:4] = 300
    columns["dz"][2, :4] = columns["dz"][3, -4:] = 75
    columns["zw"][2:4, 1:] = np.cumsum(columns["dz"][2:4], axis=1)
    columns["qke"][2:4] = .2109
    if extra_depths:
        # In the downward search, test several changes in layer depth
        # around the rounded neutral-layer work. The bottom of each
        # four-level inversion has the same theta as the parcel.
        for j, (h, drop, qke) in enumerate([
                (40, .078, .204), (40, .086, .2248), (50, .064, .2092),
                (50, .065, .2124), (60, .052, .204), (60, .053, .2079),
                (75, .045, .2211), (100, .037, .2421)], start=4):
            theta[j] = 300
            theta[j, -3] = 300 - drop
            columns["dz"][j] = 4 * h
            columns["dz"][j, -4:] = h
            columns["zw"][j, 1:] = np.cumsum(columns["dz"][j])
            columns["qke"][j] = qke
    columns.update(thl=theta.copy(), thetav=theta.copy(), qw=np.zeros_like(theta),
                   sm=np.zeros_like(theta), sh=np.zeros_like(theta), ust=np.full(len(theta), .3, np.float32))

    def run(fast, moved=False):
        _switch(monkeypatch, fast, False)
        assert (("MYNN_FAST_MATH", 1) in pbl.mynn_pbl_defines("wrf_461")) == fast
        values = {name: cp.asarray(a) for name, a in columns.items()}
        if moved:
            rng = np.random.default_rng(11)
            for a in values.values():
                nudge(a, rng)
        outputs = {}
        for initialize in (False, True):
            init = pbl.mynn_initialize_default_cuda(values, initialize_qke=initialize)
            for name in MYNN_INITIALIZE_OUTPUTS:
                outputs[f"init_{initialize}_{name}"] = cp.asnumpy(getattr(init, name))
        length = pbl.mynn_mixlength_default_cuda(values)
        outputs.update(el=cp.asnumpy(length.el), qkw=cp.asnumpy(length.qkw))
        assert all(np.isfinite(a).all() for a in outputs.values())
        return {name: a.T[:, None, :].astype(np.float64) for name, a in outputs.items()}

    ordinary, moved, fast = run(False), run(False, moved=True), run(True)
    said = faults(ordinary, fast, moved, shift=1e-5)
    assert not said, "; ".join(said)


def test_first_inversion_stops_every_plume(monkeypatch):
    """A warm land surface triggers plumes but a sharp inversion ends every one at the first interface."""
    import cupy as cp
    from gpuwm import numerics
    from gpuwm.core.mynn_pbl_gpu import mynn_dmp_mf_cuda
    from test_mynn_pbl import _dmp_mf_case, _dmp_mf_all_outputs, _dmp_mf_inputs, _dmp_mf_oracle
    from test_mynn_fast_columns_gpu import _switch

    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setattr(numerics, "_mode", "fast")
    profile = _dmp_mf_inputs(_dmp_mf_case(_dmp_mf_oracle(), "land_dry")[:6])
    profile["dz"][0, 0] = 100.
    profile["zw"][0, 1:] = profile["dz"].cumsum()
    for name in ("th", "thl", "thv"):
        profile[name][0, 1:] += 6.
    profile["tk"][0, 1:] = profile["th"][0, 1:] * profile["exner"][0, 1:]
    results = []
    for fast in (False, True):
        _switch(monkeypatch, fast, False)
        out = mynn_dmp_mf_cuda({name: cp.asarray(a) for name, a in profile.items()})
        results.append({key: cp.asnumpy(getattr(out, key)) for key in _dmp_mf_all_outputs()})
    assert results[0]["maxwidth"][0] > 300. and results[0]["ktop"][0] == 0
    for name, ordinary in results[0].items():
        assert np.isfinite(ordinary).all()
        np.testing.assert_array_equal(ordinary.view(np.uint32), results[1][name].view(np.uint32), err_msg=name)
    print("inversion", sum(a.size for a in results[0].values()), "equal words")


def test_shallow_plumes_reach_the_top(monkeypatch):
    """Truncate the GSD columns to six layers so an active plume can reach the last available interface."""
    import cupy as cp
    from gpuwm import numerics
    from gpuwm.core.mynn_pbl_gpu import mynn_dmp_mf_cuda
    from test_mynn_pbl import _dmp_mf_all_outputs, _dmp_mf_inputs
    from test_mynn_massflux_gsd41 import _cases
    from test_mynn_fast_columns_gpu import _switch
    from fast_form_columns import faults, nudge

    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setattr(numerics, "_mode", "fast")
    profiles = []
    for rows in _cases().values():
        values = _dmp_mf_inputs(rows[:6])
        values["sgm"] = np.array([[row["sgm"] for row in rows[:6]]], dtype=np.float32)
        profiles.append(values)

    def run(fast, moved=False):
        _switch(monkeypatch, fast, fast)
        inputs = {k: cp.asarray(np.concatenate([p[k] for p in profiles])) for k in profiles[0]}
        if moved:
            rng = np.random.default_rng(11)
            for a in inputs.values():
                nudge(a, rng)
        out = mynn_dmp_mf_cuda(inputs, bl_mynn_version="gsd_41", mynn_column_mass=True)
        # Put the batch on the last axis for the column-wise judge.
        result = {}
        for key in _dmp_mf_all_outputs():
            a = cp.asnumpy(getattr(out, key)).astype(np.float64)
            assert np.isfinite(a).all(), key
            result[key] = a.T.reshape(-1, 1, len(profiles))
        return result

    ordinary, nudged, fast = run(False), run(False, True), run(True)
    assert ordinary["ktop"].max() == 5
    assert (ordinary["maxmf"] != 0.).any()
    said = faults(ordinary, fast, nudged, shift=1e-5)
    assert not said, "; ".join(said)
    print(len(profiles), "shallow columns", len(fast), "outputs")
