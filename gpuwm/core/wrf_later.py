"""Kernel units as a later WRF release has them, composed at load from the unit this package keeps.

A mend of a WRF release changes a few statements of a unit.  The kept text stays as it is, for the runs, images and
checkpoints that name it; the later one is that text with the statements exchanged, under a unit name of its own.  Every
statement is found the stated number of times or the unit is refused, so a change of the kept text cannot drop a mend.

The unit is compiled by the kept one's own route with its options (:mod:`gpuwm.core.kernels`, which holds none of this).
"""
from __future__ import annotations

from gpuwm.core.device_cache import cuda_cache

#: The kept text: the code of WRF 4.6.1 to 4.8.0, and what a file without one of the keys below ran.
KEPT = "wrf_480"

#: RunConfig key -> its values, the default first.
VERSIONS = {
    "fogdes_version": ("wrf_481", "wrf_480"),
    "km5_version": ("wrf_481", "wrf_480"),
    "diff_opt1_version": ("wrf_481", "wrf_480"),
    "mu_relax_version": ("wrf_481", "wrf_480"),
}

_SNOW470_FIRST_STEP = (
    ("""            const float zsfac = 1.0610329281846020e-9f;
            const double lambda_inverse = pow(
                (double)rho * (double)snow * (double)zsfac, 0.25);
            snow_number = (float)(
                lambda_inverse * (double)3000000.0f
""", """            const float zsfac = 1.0610329455318368e-11f;
            const double lambda_inverse = pow(
                (double)rho * (double)snow * (double)zsfac, 0.25);
            snow_number = (float)(
                lambda_inverse * (double)300000000.0f
""", 1),)

#: Unit -> (the kept unit, where in its text the edits end or None, ((statement, the later one, times found), ...)).
UNITS = {
    # WRF 4.8.1 phys/module_bl_fogdes.F:122-150: a droplet falls out of its own layer, so the flux through an interface is
    # that of the cloud water above it, not of the mean of the two layers.
    "fogdes_wrf481": ("fogdes", None, (
        ("const float mean0 = 0.5f * (qc[FOGDES_AT(1)] + q0);", "const float mean0 = qc[FOGDES_AT(1)];", 1),
        ("const float meanp = 0.5f * (qc[FOGDES_AT(k + 1)] + qk);", "const float meanp = qc[FOGDES_AT(k + 1)];", 1),
        ("const float meanm = 0.5f * (qc[FOGDES_AT(k - 1)] + qk);", "const float meanm = qk;", 1))),
    # WRF 4.8.1 dyn_em/module_diffusion_em.F, SMS-3DTKE: the momentum terms of the nonlocal mixing are cleared where a column
    # no longer convects (:5156-5159), the share of the mixing the grid does not resolve multiplies the entrainment flux
    # once and not twice (:5222-5226), and the BouLac length downward has its sign in a layer of constant theta (:2834).
    "km5_wrf481": ("km5", None, (
        ("    } else pblflg=false;\n    // WRF does not overwrite GAMU/GAMV in the stable arm. Retain state.\n",
         "    } else { pblflg=false; gamu[col]=0.0f; gamv[col]=0.0f; }\n", 1),
        ("hfxpbl=(amf3+bmf3)*pth;", "hfxpbl=amf3+bmf3;", 1),
        ("tl=(e-prev)/(beta*(K5(theta,iz)-th));", "tl=(e-prev)/(beta*(dir>0 ? K5(theta,iz)-th : th-K5(theta,iz)));", 1))),
    # WRF 4.8.1 dyn_em/module_big_step_utilities_em.F:2854-2855: along coordinate surfaces (diff_opt = 1) the mixing of the
    # south-north wind through the south and north faces of its cell carries the air's mass, as every other flux does.
    "diff_opt1_wrf481": ("diff_opt1", None, (
        ("ym=d1mul(q.kval(k,j-1,i),rdy);", "ym=d1mul(d1mul(q.mass(k,j-1,i),q.kval(k,j-1,i)),rdy);", 2),
        ("yp=d1mul(q.kval(k,j,i),rdy);", "yp=d1mul(d1mul(q.mass(k,j,i),q.kval(k,j,i)),rdy);", 2))),
    # WRF 4.8.1 phys/module_diag_hailcast.F:650: the frozen share of a parcel's cloud water falls to nought over the 7 K between
    # 242.155 and 235.155 K, not over the first 5 of them.  The stone model of WRF, which comes first in the unit.
    "hail_wrf481": ("hail", "struct HailColumnWrf39 {", (
        ("icefactor = ((1-lake_div(((242.155f-tca(k))),5.f)));", "icefactor = ((1-lake_div(((242.155f-tca(k))),7.f)));", 1),)),
    # WRF 4.8.1 dyn_em/module_small_step_em.F:1104-1116: the pull of the column mass toward the boundary data moves the mass
    # and the divergence damping's tendency, and is left out of omega, so each layer gains its share where it stands and
    # nothing enters through the model top.  Inside the specified rows, which these statements never see, the mass tendency
    # is that pull alone.  In order: strict numerics, no map factors, map factors, the fast and the ordinary form of these.
    "acoustic_wrf481": ("acoustic", None, (
        ("(c1h[k]*dmdt+dvdxi+c1h[k]*rmu_t[c])", "(c1h[k]*dmdt+dvdxi+c1h[k]*0.0f)", 1),
        ("wwk -= dnw[k] * (c1h[k] * (dmdt_pp + rmu) + dvp);", "wwk -= dnw[k] * (c1h[k] * dmdt_pp + dvp);", 1),
        ("wwk -= dnw[k] * (c1h[k] * (dmdt_pp + rmu) + m2 * dvp) / msft[c];",
         "wwk -= dnw[k] * (c1h[k] * dmdt_pp + m2 * dvp) / msft[c];", 1),
        ("real mass_div = __fmaf_rn(c1h[k], dmdt_pp + rmu, arn_mul(m2, dvp));",
         "real mass_div = __fmaf_rn(c1h[k], dmdt_pp, arn_mul(m2, dvp));", 1),
        ("real dmdt_rmu = dmdt_pp + rmu;", "real dmdt_rmu = dmdt_pp;", 1))),
    # WRF 4.7.0 phys/module_mp_nssl_2mom.F:5331, calcnfromq: snow that arrives without a number takes the intercept 3.0e8 per
    # m4, not 3.0e6.  RunConfig.nssl_snow_number; the snow a cumulus scheme hands over (calcnfromcuten) keeps 3.0e6.
    "nssl2_driver_support_snow470": ("nssl2_driver_support", None, _SNOW470_FIRST_STEP),
    "nssl2_shape_driver_snow470": ("nssl2_shape_driver", None, _SNOW470_FIRST_STEP),
    "nest_microphysics_snow470": ("nest_microphysics", None, (
        ("""        const float zsfac = 1.0610329281846020e-9f;
        const double lambda_inverse = pow(
            (double)rho * (double)snow * (double)zsfac, 0.25);
        const double n1 = lambda_inverse * (double)3000000.0f;
""", """        const float zsfac = 1.0610329455318368e-11f;
        const double lambda_inverse = pow(
            (double)rho * (double)snow * (double)zsfac, 0.25);
        const double n1 = lambda_inverse * (double)300000000.0f;
""", 1),)),
}


#: RunConfig key -> the options that read it, each with the values of it that do.
READ_WHEN = {
    "fogdes_version": (("grav_settling", (1, 2)),),
    "km5_version": (("km_opt", (5,)),),
    "diff_opt1_version": (("diff_opt", (1,)),),
    "mu_relax_version": (("specified", (1,)), ("nested", (1,))),
}

#: Every key 3.1.4 moved to WRF 4.8.1's form -> the options that read it, each with the values of it that do.
MOVED_IN_3_1_4 = {
    "ntu_version": (("mp_physics", (56,)),),
    "udm_version": (("mp_physics", (27,)),),
    "wdm7_version": (("mp_physics", (26,)),),
    "shinhong_version": (("bl_pbl_physics", (11,)),),
    **READ_WHEN,
}


def moved_since(earlier, cfg) -> tuple[str, ...]:
    """The keys of which ``cfg`` runs WRF 4.8.1's form and the settings ``earlier`` (a mapping) had the one before it.

    A mapping without the key ran the earlier form."""
    return tuple(key for key, options in MOVED_IN_3_1_4.items()
                 if getattr(cfg, key) == "wrf_481" and earlier.get(key, KEPT) != "wrf_481"
                 and any(getattr(cfg, option) in values for option, values in options))


def kept(name: str) -> str:
    """The kept unit ``name`` is composed from; ``name`` itself where it is a kept one."""
    return UNITS[name][0] if name in UNITS else name


def unit(name: str, version: str) -> str:
    """The unit that holds ``name``'s kernels under ``version``."""
    return f"{name}_wrf481" if version == "wrf_481" else name


def chosen(name: str, cfg) -> str:
    """The unit of ``name`` that ``cfg`` asks for by its ``name + "_version"``."""
    key = f"{name}_version"
    return unit(name, getattr(cfg, key, VERSIONS[key][0]))


def mu_relaxation_held(cfg) -> bool:
    """``mu_relax_version = "wrf_481"`` on a domain with boundary data: the pull of the column mass toward them, formed from
    the step's first state, acts in all three stages and not in the first alone, and stays out of omega."""
    return (getattr(cfg, "mu_relax_version", "wrf_480") == "wrf_481"
            and bool(getattr(cfg, "specified", False) or getattr(cfg, "nested", False)))


def acoustic(cfg) -> str:
    """The unit of ``cfg``'s acoustic mass, omega and heat update (:func:`mu_relaxation_held`)."""
    return unit("acoustic", "wrf_481" if mu_relaxation_held(cfg) else "wrf_480")


def edited(name: str, source: str) -> str:
    """``source``, the kept unit's composed text, as the unit ``name`` has it."""
    _, end, edits = UNITS[name]
    if end is not None and source.count(end) != 1:
        raise RuntimeError(f"{name}: {end!r} is not in the kept text once")
    head, tail = (source, "") if end is None else (source[:source.index(end)], source[source.index(end):])
    for statement, later, times in edits:
        if head.count(statement) != times:
            raise RuntimeError(f"{name}: a statement of the kept text moved, found {head.count(statement)} times and not "
                               f"{times}: {statement[:120]!r}")
        head = head.replace(statement, later)
    return head + tail


def source(name: str, defines: tuple[tuple[str, int], ...] = ()) -> str:
    """The text NVRTC is given for ``name``, a kept unit or one of :data:`UNITS`."""
    from gpuwm.core import kernels
    text = (kernels.module_source_int_defines(kept(name), defines) if defines else kernels.module_source(kept(name)))
    return edited(name, text) if name in UNITS else text


@cuda_cache(maxsize=None)
def module(name: str, defines: tuple[tuple[str, int], ...] = ()):
    """The compiled unit, by the route :mod:`gpuwm.core.kernels` compiles the kept one."""
    from gpuwm.core import kernels
    base = kept(name)
    if name not in UNITS:
        return kernels.load_module_int_defines(name, defines) if defines else kernels.load_module(name)
    text = source(name, defines)
    tier = ",".join(f"{key}={value}" for key, value in defines)
    key = f"{kernels.MODULE_KEY_ROOT}:{name}" + (f"[{tier}]" if tier else "")
    if base in kernels._DIFFUSION_MODULES:
        from gpuwm.wrf_exact import DIFFUSION_ENABLED
        options = tuple(o for o in kernels.DIFFUSION_OPTIONS
                        if DIFFUSION_ENABLED or "DGPUWM_WRF_EXACT_C_DIFFUSION" not in o)
        compiled = kernels.compile_diffusion_source(text, key, options)
        from gpuwm.physics_params import note_compiled
        note_compiled(base, compiled)
        return compiled
    if base in kernels._NO_FTZ_MODULES:
        return kernels.compile_noftz_module(base, text, key)
    if kernels.module_options(base) != ("-std=c++17",):
        return kernels._load_module_without_fmad(name, text, kernels.module_options(base))
    import cupy as cp
    from gpuwm.certify.kernel_manifest import record_module
    from gpuwm.physics_params import note_compiled
    compiled = cp.RawModule(code=text, options=("-std=c++17",), name_expressions=None)
    kernels._compile_observed(compiled, key)
    note_compiled(base, compiled)
    record_module(key, source=text, options=("-std=c++17",), module=compiled)
    return compiled


def get_kernel(name: str, function: str, defines: tuple[tuple[str, int], ...] = (), shape: tuple[int, int, int] = ()):
    """One stable function of a kept unit or of one of :data:`UNITS`, ``shape`` as the loader's own (nz, ny, nx)."""
    from gpuwm.core import kernels
    if name not in UNITS:
        return (kernels.get_kernel_int_defines(name, function, defines) if defines else
                kernels.get_kernel(name, function, shape) if shape else kernels.get_kernel(name, function))
    if shape:
        from gpuwm.core.kernel_shape import shape_defines
        defines = shape_defines(kept(name), function, shape)
    return kernels._watch(module(name, defines).get_function(function), name, function)


def drop_unread(values: dict) -> None:
    """Leave out of a checkpoint's or a document's settings each key no scheme reads, or that names what a file without it
    ran: those runs keep the bytes they had."""
    for key, readers in READ_WHEN.items():
        read = any(int(values.get(option, 0) or 0) in reads for option, reads in readers)
        if not read or values.get(key, KEPT) == KEPT:
            values.pop(key, None)


def refusal(cfg) -> str | None:
    """Why one of the version keys cannot run as set, or None.  The plan review hands over a few settings only."""
    for key, values in VERSIONS.items():
        value = getattr(cfg, key, values[0])
        if value not in values:
            return f"{key} = {value!r} must be one of {', '.join(repr(v) for v in values)}"
    return None
