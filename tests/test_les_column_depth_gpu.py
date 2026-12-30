"""Compare rotated acoustic mass and W launches with their single-pass form."""
import numpy as np
import pytest
from conftest import requires_gpu
from les_tiny import fill_tiny

pytestmark = [requires_gpu, pytest.mark.gpu]


@pytest.mark.parametrize("nz", [80, 81, 96, 128, 129, 160, 256, 300, 320])
@pytest.mark.parametrize("tiny", [False, True])
def test_storm_column_words(nz, tiny):
    import cupy as cp
    from gpuwm.core import acoustic_columns as columns
    from gpuwm.core.arwen_plus_acoustic import _kernel

    from gpuwm.core.preflight import read_compile_platform
    from gpuwm.core.storm_platform import AUDITED_PLATFORMS

    if read_compile_platform() not in AUDITED_PLATFORMS:
        pytest.skip("the streamed column requires an audited compiler")
    ny, nx = 13, 35
    rng = np.random.default_rng(2347 + nz)
    mu_name = "advance_mu_th_msf_fast"
    w_name = "advance_w_phi_msf_fast"
    stage = columns._stage_source()
    # Unpack the very same launch parameters used by the stage binder.

    def names(entry):
        return [p.split()[-1] for p in columns._step_signature(stage, entry)[1]]

    mass, vertical = names(mu_name), names(w_name)
    mu = columns._get_compact_kernel(mu_name, True)
    w = columns._get_compact_kernel(w_name, True)
    source, mi, wi = columns._streamed_step(False)
    stream = _kernel("streamed_stage", lambda: source, "column_step")
    phase = [mass[i] for i in mi] + [vertical[i] for i in wi]
    opts = dict(nz=nz, ny=ny, nx=nx, base3d=1, write_mudf=1, compute_rf=1, moist_cq=1,
                open_x=1, open_y=1, spec_zone=1, boundary_x=1, boundary_y=1, top_lid=int(tiny))
    lengths = dict(cf1=1.25, cf2=-.5, cf3=.25, rdx=.003, rdy=.003, dtau=5/12,
                   epssm=.1, dampmag=.2, zdamp=5000.)
    params = {k: np.int32(v) for k, v in opts.items()}
    params.update({k: np.float32(v) for k, v in lengths.items()})
    backgrounds = dict(msft=1., msfu=1., msfv=1., mub2d=85000., thb=300., alt=1.,
                       c1f=.95, c1h=.95, c2f=400., c2h=400., c2a=95000., alpha=.92,
                       fnp=.5, fnm=.5, dnw=-1/nz, rdn=-nz, rdnw=-nz, ht=500.)
    arrays = {}
    for index, key in enumerate(dict.fromkeys(mass + vertical)):
        if key in params or key == "theta_ave":
            continue
        stagger_x, stagger_y = key in ("u", "u_pp", "msfu"), key in ("v", "v_pp", "msfv")
        shape = (nz+1, ny+stagger_y, nx+stagger_x)
        if key in ("mu_pp", "mu_pp_old", "mudf", "ht", "mup", "mub2d", "dmdt_rf_cache",
                   "msfu", "msfv", "msft", "rmu_t"):
            shape = shape[1:]
        a = rng.standard_normal(shape, dtype="f4") * np.float32(.002)
        if key == "phb":
            a += np.arange(nz+1, dtype="f4")[:, None, None] * np.float32(1800.)
        elif key in backgrounds:
            a += np.float32(backgrounds[key])
        elif tiny:
            fill_tiny(a, index)
        arrays[key] = cp.asarray(a)

    def prepare():
        values = {k: a.copy() for k, a in arrays.items()}
        values["theta_ave"] = values["al_pp"]
        return dict(values, **params)

    ref, result = prepare(), prepare()
    grid, block = ((nx * ny + 127) // 128,), (128,)
    for cold in (1, 0):
        ref["compute_rf"] = result["compute_rf"] = np.int32(cold)
        mu(grid, block, tuple(ref[k] for k in mass))
        w(grid, block, tuple(ref[k] for k in vertical))
        stream(grid, block, tuple(result[k] for k in phase))
        for k in arrays:
            np.testing.assert_array_equal(result[k].get().view("u4"), ref[k].get().view("u4"),
                                          err_msg=f"{k} cold={cold}")
