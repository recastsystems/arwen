"""CPU-only source predictions for the first regional dynamics sweep.

Build the same translation units as the live loaders without loading modules,
choosing a device, or filling a loader cache. An option selected only at
launch can make the prediction miss. The live compiler's full key is final.
"""
from __future__ import annotations

from gpuwm.early_physics import final_request


def _direct(unit, code, options, filename=None):
    return final_request(unit, code, options, filename or unit + ".cu", "direct")


def _cupy(unit, code, options=("-std=c++17",)):
    return final_request(unit, code, options, None, "cupy")


def _diffusion(fields, unit="diff_opt1"):
    from gpuwm.core import arwen_plus_rk3_slow as slow, coordinate_filter, kernels, wrf_later

    # The direct diffusion compiler uses the default NVRTC program name.
    source, tag = wrf_later.source(unit), unit.removeprefix("diff_opt1")
    opts = kernels.module_options("diff_opt1")
    for stag in (1, 2, 3):
        code = (source + f"\n#define DRY_STAG {stag}\n#define DRY_IS_THETA 0\n"
                + coordinate_filter._DRY_CUDA)
        yield _direct(f"coordinate_filter_dry[{stag},0]{tag}", code, opts, "kern.cu")
    code = (source + f"\n#define MIX_ROWS {len(fields)}\n#define SAVE_SOURCES 0\n"
            + coordinate_filter._CUDA)
    yield _direct(f"coordinate_filter_occ[{len(fields)},0]{tag}", code, opts, "kern.cu")
    yield _direct("bounded_coordinate" + tag, slow._bounded_coordinate_source(unit),
                  kernels.DIFFUSION_OPTIONS, "kern.cu")
    # dycore._diff6_interior for the separate, forced-boundary pass.
    marker = 'extern "C" __global__'
    code = kernels.module_source("diff6").replace(
        marker, "#undef PERIODIC\n#define PERIODIC(i, n) (i)\n" + marker)
    yield _direct("diff6_interior", code.replace("size_t", "int"),
                  kernels.module_options("diff6"), "kern.cu")


def _full_diffusion(cfg):
    """diff_opt = 2: the ordered stresses and fluxes, then the filter, several mass rows to a launch."""
    from gpuwm.core import arwen_plus_mixing as mixing, kernels, mixing_ordered

    yield _direct("mixing_ordered", mixing_ordered.source(), mixing_ordered._OPTIONS, "kern.cu")
    yield _direct("smag2d", kernels.module_source("smag2d"), kernels.DIFFUSION_OPTIONS, "kern.cu")
    code = kernels.module_source("diff6") + "\n#define ARWEN_PLUS_DIFF6_SECTION 1\n" + mixing._CUDA
    yield _direct("arwen_plus_diff6_v4", code, kernels.module_options("diff6"))


def _scalar_units(fields):
    """The stages of the Thompson package, which keep their own record of the dry blocks."""
    from gpuwm.core import dycore_fast, scalar_pack as sp

    stage = sp._face_tiles(sp._ordered_fluxes(sp.unit_source()), 3)
    if sp.activity_enabled():
        for n in dict.fromkeys(map(len, sp._batches(fields, sp.STAGE_MAX))):
            yield _direct(*sp._activity_unit(stage, n, noted=True))
            yield _direct(*sp._activity_unit(stage, n, middle=True))
        for n in dict.fromkeys([1, *map(len, sp._batches(fields[1:], 4))]):
            yield _direct(*sp._activity_unit(stage, n, sweep=True))
        return
    sweep = sp._mark_occupied(stage)
    sweep += (f"\n#define PACK_SWEEP_ROWS {sp._sweep_rows(3)}\n#define PACK_OCCUPIED 1\n"
              + sp._ORDERED_SWEEP)
    for width, code, registers in ((sp.STAGE_MAX, stage, 48), (sp.LIMITER_MAX, sweep, 56)):
        for n in dict.fromkeys(map(len, sp._batches(fields, width))):
            opts = dycore_fast.FAST_UNIT_OPTIONS + (
                f"-DPACK_N={n}", f"-maxrregcount={registers}")
            yield _direct(f"scalar_pack[{n}]", code, opts)


def _nssl_scalars(fields, *, activity=True):
    """The ordered middle stage is present only with rolling sources.

    A run with prognostic TKE or observation nudging keeps the dense stages.
    """
    from gpuwm.core import dycore_fast, scalar_pack as sp

    if sp._USE_STAGE_OCCUPANCY or sp.STAGE_MAX != 6:
        return
    stage = sp._face_tiles(sp._ordered_fluxes(sp.unit_source()), 3)
    if activity and sp.activity_enabled():
        for n in dict.fromkeys(map(len, sp._batches(fields, sp.STAGE_MAX))):
            yield _direct(*sp._activity_unit(stage, n))
            for window in (False, True):
                yield _direct(*sp._activity_unit(stage, n, middle=True, window=window))
        # Vapor certifies each sweep block before the other species run.
        for n in dict.fromkeys([1, *map(len, sp._batches(fields[1:], 4))]):
            for window in (False, True):
                yield _direct(*sp._activity_unit(stage, n, sweep=True, window=window))
        return
    sweep = (stage + f"\n#define PACK_SWEEP_ROWS {sp._sweep_rows(3)}\n"
             + "#define PACK_OCCUPIED 0\n" + sp._ORDERED_SWEEP)
    for label, code, width, registers in (
            ("stage", stage, sp.STAGE_MAX, 48),
            ("middle", sp._middle_stage(stage), sp.STAGE_MAX, 48),
            ("sweep", sweep, 2, 56)):
        for n in dict.fromkeys(map(len, sp._batches(fields, width))):
            opts = dycore_fast.FAST_UNIT_OPTIONS + (
                f"-DPACK_N={n}", f"-maxrregcount={registers}")
            name = f"scalar_pack[{n}]"
            yield _direct(name + "." + label, code, opts, name + ".cu")


def _slow_units():
    from gpuwm.core import dycore_fast, kernels, rk_stage_fused as rk
    from gpuwm.core import rk_increments, tendency_coupling

    # The stage-A block-edge no-contraction options apply to the ordered
    # initializer as well. Retain its exact filename and operation order.
    fast = dycore_fast.FAST_UNIT_OPTIONS
    code = dycore_fast.unit_source("dycore_slow_fast").replace("size_t", "int")
    yield _direct("ordered_stage_init", code, rk._ORDERED)
    yield _direct("couple_pbl_faces", tendency_coupling._COMPOSED_SOURCE, fast)
    yield _direct("rk_thermal", rk_increments._THERMAL, fast)
    if dycore_fast.deformation_enabled():
        code = (kernels._preamble().replace("size_t", "int")
                + "typedef int SmagIndex;\n"
                + (dycore_fast._KDIR / "smag_deform_fast.cu").read_text(encoding="utf-8"))
        yield _direct("smag_deform_mapped", code, (*fast, "-DGPUWM_SMAG_MAPPED=1"))


def _rk_units(shape, orders=(3, 3)):
    from gpuwm.core import dycore_fast, kernels, kernel_shape, rk_stage_fused as rk

    mode = rk.stage_mode()
    if mode not in ("safe", "wide") or not rk._allowed() or not rk.holds_orders(mode == "wide", orders):
        return
    for first, entry, opts in ((True, "stage_a", rk._ORDERED),
                               (False, "stage_b", dycore_fast.FAST_UNIT_OPTIONS)):
        its = (3, 3) if first else orders
        yield _direct(rk.stage_tag(shape, mode, its) + "_" + entry, rk.source(shape, mode == "wide", first, its), opts)
    yield _direct("rk_stage_c_aux", rk._AUX_STAGE_C_CUDA, dycore_fast.FAST_UNIT_OPTIONS)
    defines = kernel_shape.shape_defines("lbc_state", "state_specified_relaxation", (1, *shape[1:]))
    if defines:
        yield _cupy("lbc_state", kernels.module_source_int_defines("lbc_state", defines),
                    kernels.module_options("lbc_state"))


def _acoustic_units(shape, later="acoustic"):
    from gpuwm.core import acoustic_columns as cols, acoustic_fusion as fusion
    from gpuwm.core import kernels

    yield _cupy("compact_coefs", cols._coefficient_source())
    yield _cupy(cols._label("compact_stage", later), cols._stage_source(later))
    # The boundary ring's w and phi are in the ordinary unit. It and the wind
    # launch take the grid as arguments: every domain asks for these texts.
    yield _cupy("acoustic", kernels.module_source("acoustic"), kernels.module_options("acoustic"))
    # _audit_options also probes the card for the architecture flag. It
    # selects no code in this acoustic unit, so never query it here.
    unit = fusion.joined_unit(fusion.acoustic_source(), True, False, False, ("-std=c++17",))[0]
    yield _cupy("acoustic_uv_substep", unit)
    if shape is None:
        return
    # acoustic_fusion._mean_uv_kernel uses two traversals and two
    # different bodies, one to seed the winds and one to accumulate.
    pairs = shape[1] * shape[2] >= 384 * 1024
    coordinates = fusion._UV_PAIRS if pairs else fusion._UV_ROWS
    prefix = unit[:unit.index("{", unit.index("void " + fusion.UV_ENTRY + "("))]
    first = prefix.rstrip()[:-1] + """,
        real* __restrict__ sum_u, real* __restrict__ sum_v,
        const real* __restrict__ ref_u, const real* __restrict__ ref_v)
""" + fusion._FIRST_WINDS.replace("{coordinates}", coordinates)
    later = fusion._paired_winds(prefix, fusion._MAPPED_UV_BODY.replace("{coordinates}", coordinates))
    yield _cupy("acoustic_uv_first", first)
    yield _cupy("acoustic_uv_later", later)


def requests(experiment, cfg, shape):
    """Emit predictions for the fast, mapped moist-theta root with MP8 or MP18.

    Pass None before window selection to request only size-independent
    kernels. The complete pass can be deduplicated by final NVRTC key.
    """
    from gpuwm.core import regional_speed, arwen_plus
    if (not regional_speed.fast_defaults_active() or regional_speed.strict_requested()
            or regional_speed._adjoint_attached() or not arwen_plus.moist_coordinates(cfg)
            or cfg.mp_physics not in (8, 18) or cfg.rk_ord != 3 or not cfg.moist
            or cfg.open_x or cfg.open_y or cfg.spec_zone < 1):
        return
    if shape is not None:
        nz, ny, nx = shape = tuple(map(int, shape))
        if (nz != cfg.nz or not 3 <= nz < 65535 or min(ny, nx) < 7
                or (nz + 1) * (ny + 1) * (nx + 1) >= 2**31):
            return
    from gpuwm.core import advection, arwen_plus_acoustic, dycore_fast, moist, scalar_pack, wrf_later
    nssl = cfg.mp_physics == 18
    fields = moist.SPECIES + (moist.NSSL_SPECIES if nssl else
                              moist.ICE_MASS_SPECIES + moist.THOMPSON_NUMBER_SPECIES)
    if cfg.diff_6th_opt == 2 and arwen_plus.on("ARWEN_PLUS_MIXING", cfg):
        yield from _full_diffusion(cfg) if cfg.diff_opt == 2 else _diffusion(
            fields, wrf_later.chosen("diff_opt1", cfg))
    if (cfg.moist_adv_opt == cfg.scalar_adv_opt == 1 and cfg.nz <= 64
            and advection.vertical_orders(cfg)[0] == 3
            and advection.scalar_horizontal_order(cfg) == 5
            and arwen_plus.on(scalar_pack.PART, cfg)):
        if nssl:
            yield from _nssl_scalars(
                fields, activity=cfg.km_opt not in (2, 5) and not cfg.obs_nudge_opt)
        else:
            yield from _scalar_units(fields)
    if dycore_fast.slow_enabled() and arwen_plus.on("ARWEN_PLUS_RK3_SLOW", cfg):
        yield from _slow_units()
        if shape is not None:
            yield from _rk_units(shape, advection.vertical_orders(cfg))
    if dycore_fast.acoustic_enabled() and arwen_plus_acoustic.enabled(cfg):
        yield from _acoustic_units(shape, wrf_later.acoustic(cfg))
