"""Sparse fast-default NSSL kernels built from the graded default units.

Keep the pinned WRF and ordinary translation units intact. Only change the
listed entry points, with the same preamble, numerical options and active
cell arithmetic. The common loader still owns all other functions.
"""
from pathlib import Path

from gpuwm.core.device_cache import cuda_cache


def enabled():
    from gpuwm import numerics, wrf_exact
    from gpuwm.core import regional_speed

    return (not wrf_exact.ENABLED and regional_speed.fast_defaults_active()
            and not numerics.is_strict() and not regional_speed._adjoint_attached())


def diagnostic_ccn_enabled():
    """Allow the diagnostic form only under the usual fast arithmetic contract."""
    import os
    from gpuwm.core import regional_speed
    return (os.environ.get("GPUWM_NSSL2_DIAGNOSTIC_CCN", "1") == "1"
            and enabled() and regional_speed._mode_now() == "fast"
            and not regional_speed.wrf_exact_requested())


def fall_height(nz):
    """Keep prebuilt heights, then round to the eight-column warp boundary.

    Blocks of four or two columns use eight or sixteen levels per warp.
    """
    if nz > 128:
        import os
        if nz > 320 or os.environ.get("GPUWM_NSSL2_DEEP_FALLOUT") != "1":
            return None
        # Two adjacent columns share a warp, sixteen levels apiece.
        return 16 * ((nz + 15) // 16)
    if nz > 80:
        return 4 * ((nz + 3) // 4)
    return 80 if nz > 64 else 52 if nz == 49 else 64


def _fall_layout(height, width):
    """Choose the physical block for a direct Registry launch."""
    if height in (52, 64, 80):
        if width not in (None, 8):
            raise ValueError("Prebuilt Registry fallout requires eight columns")
        return 8, height
    if 128 < height <= 320 and width in (None, 2):
        return 2, 16 * ((height + 15) // 16)
    if not 80 < height <= 128 or width not in (None, 4, 8):
        raise ValueError("Deep fallout requires 4 or 8 columns at 81 to 128 levels or 2 at 129 to 320")
    # SM 12.0 has 48 warps. Above 96 levels only one eight-column
    # block fits, while three four-column blocks fit through 128.
    if width is None:
        width = 8 if height <= 96 else 4
    levels = 32 // width
    return width, levels * ((height + levels - 1) // levels)


def _supported_depth(height, device):
    # Keep the planner and launcher on the same compiler contract.
    from gpuwm.core.storm_platform import NSSL_ABOVE_128, checked
    return height <= 128 or checked(getattr(device, "compile_platform", None), NSSL_ABOVE_128)


def direct_fall(nz):
    """The block height that may run on this device, or None.

    All forms above 64 levels use the deep fallout compiler gate.
    """
    height = fall_height(nz)
    if height is not None and height > 64:
        from gpuwm.core.preflight import live_device_local_memory_profile
        from gpuwm.core.storm_platform import audited_device
        device = live_device_local_memory_profile()
        if not _supported_depth(height, device) or not audited_device(device, "LES_NSSL_80"):
            return None
    return height


def first_fall(nz, arch=None):
    """The block height of the fallout behind the ordinary gather (a first step, cumulus rates, another background CCN)
    of a column above 64 levels, or None where the serial entries for 256 levels or more run.

    Those keep whole columns on the stack, and the card sets it aside for every thread it can hold: 3.5 GB on an
    RTX 5090 and 1.4 GB on an RTX 5070 Ti, from the first step to the end of the run. ``arch`` is the card's, where the
    caller knows it.
    """
    if nz <= 64 or not enabled():
        return None
    if arch is None:
        import cupy as cp
        arch = cp.cuda.Device().compute_capability
    if arch != "120":
        return None
    return direct_fall(nz)


def falls_in_registers(nz, profile):
    """Whether a column of ``nz`` levels never launches the serial entries for 256 levels or more on this card (see `first_fall`)."""
    from gpuwm.core.storm_platform import checked
    if nz <= 64 or fall_height(nz) is None or not enabled() or getattr(profile, "backend", None) != "cuda":
        return False
    platform = profile.compile_platform
    return (_supported_depth(nz, profile) and checked(platform, "LES_NSSL_80")
            and platform[0] == "120")


def _without_serial_falls(source):
    """The driver's unit without the serial solvers, which a deep block does not launch, for a shorter compile."""
    import re
    source, removed = re.subn(
        r'extern "C" __global__ void nssl2_\w+_sediment_(?:cached_)?(?:64|256)\(.*?\n}',
        "", source, flags=re.S)
    if removed != 14:
        raise RuntimeError("NSSL serial fallout entry points changed")
    return source


def _fall_tables(source):
    """Place the nine-point fall-speed tables in read-only device memory.

    NVRTC otherwise materializes the indexed arrays in each thread's
    local frame. Keep the original constants and interpolation arithmetic.
    Both copies of the GS density grid must have the same coefficients.
    """
    import re

    records = {}

    def collect(match):
        name, values = match.groups()
        if name in records and records[name].split() != values.split():
            raise RuntimeError(f"NSSL fall-speed grids diverged for {name}")
        records[name] = values
        return ""

    body = re.sub(
        r"const float (density_table|coefficient_table|exponent_table|fall_a_table|"
        r"fall_b_table|table_density|table_coefficient|table_exponent)\[9\] = (\{[^}]+\});",
        collect, source)
    if len(records) not in (3, 5):
        raise RuntimeError("NSSL fall-speed coefficients changed")
    return "".join(f"__constant__ const float {name}[9] = {values};\n"
                   for name, values in records.items()) + body


def _coalesced(source, reduction, width, height):
    """Run independent columns side by side with one thread per level.

    x is the contiguous dimension in the model. Each warp therefore
    contains 32 / width levels in each of width columns. The disjoint
    lane masks reduce rates separately and the partial maxima use a
    column-private bank of shared memory.
    """
    import re

    if (height * width % 32 or not (
            width == 2 and 128 < height <= 320 or
            width in (4, 8) and (height in (52, 64) or 80 <= height <= 128))):
        raise ValueError("NSSL fallout requires whole warps in one block")
    levels = 32 // width
    warps = height // levels
    # Five fluxes have a zero top face at index nz. Place the warp
    # maxima after the last face, with one independent slab per column.
    stride = 384 + levels
    if height >= 80:
        if height == 80 and width != 8:
            raise ValueError("80-level fallout requires eight columns")
        faces = height + 1
        for rank, multiplicity in enumerate((5, 5, 4, 2, 1, 5)):
            before = f"shared_sediment + {rank * 65};"
            if source.count(before) != multiplicity:
                raise RuntimeError("NSSL shared flux layout changed")
            source = source.replace(before, f"shared_sediment + {rank * faces};")
        # An odd multiple keeps the columns in distinct shared banks.
        groups = (5 * faces + warps + levels - 1) // levels
        stride = (groups | 1) * levels
    group = sum(1 << bit for bit in range(0, 32, width))
    old = """    const int column = blockIdx.x;
    const int k = threadIdx.x;
    if (column >= ny * nx) return;"""
    if source.count(old) != 5:
        raise RuntimeError("NSSL shallow column indexing changed")
    source = source.replace(old, f"""    const int column = blockIdx.x * {width} + threadIdx.x;
    int k = column < ny * nx ? threadIdx.y : nz;""")
    # These replacements are coupled. Pairing the new thread layout
    # with a single shared flux slab would race adjacent columns. Losing
    # the edge checks would let padded lanes read or clear another level.
    def replace_once(before, after):
        nonlocal source
        if source.count(before) != 1:
            raise RuntimeError(f"NSSL shallow block layout changed at {before!r}")
        source = source.replace(before, after)

    replace_once("    __shared__ float storage[389];\n    return storage;",
                 f"""    __shared__ float storage[{width}][{stride}];
    return storage[threadIdx.x];""")
    replace_once("    const int col = blockIdx.x;\n    const int level = threadIdx.x;",
                 f"""    const int col = blockIdx.x * {width} + threadIdx.x;
    const int level = threadIdx.y;""")
    replace_once("__syncthreads_or(level < nz", "__syncthreads_or(col < ncol && level < nz")
    replace_once("if (!level) receipt[col]", "if (!level && col < ncol) receipt[col]")
    # Limit live partial maxima in the deeper reductions.
    unroll = " 4" if height > 80 else ""
    source = source.replace(reduction, f"""    const unsigned group = {hex(group)}u << threadIdx.x;
    const unsigned mx = __reduce_max_sync(group, __float_as_uint(maximum_courant_rate));
    if (threadIdx.y % {levels} == 0) rates[threadIdx.y / {levels}] = __uint_as_float(mx);
    __syncthreads();
    maximum_courant_rate = 0.0f;
    #pragma unroll{unroll}
    for (int j = 0; j < {warps}; ++j)
        maximum_courant_rate = fmaxf(maximum_courant_rate, rates[j]);""")

    # No early thread exits. k == nz is the inactive level for padding,
    # a column with no fall, or a column whose own substeps are finished.
    # All lanes must agree on whether another iteration is needed.
    source, cleared = re.subn(
        r"(if \(maximum_courant_rate == 0.0f\) \{\n        if \(k == 0\) [^;]*;\n)        return;",
        r"\1        k = nz;", source)
    pattern = (r"(    float surface_mean_flux = 0.0f;\s+)"
               r"for \(int step = 0; step < substeps; \+\+step\) \{"
               r"((?:(?!\n}).)*?)\n        __syncthreads\(\);\n    \}\n\n    if \(k < nz\)")
    def substeps(match):
        start, flux = match.groups()
        if height == 64:
            return start + """const int my_level = k;
    for (int step = 0; __syncthreads_or(step < substeps); ++step) {
        const int k = step < substeps ? my_level : nz;""" + flux + """
    }

    if (k < nz)"""
        # Every column takes at least one iteration (inactive lanes use
        # k == nz). Vote for the next iteration at the existing flux
        # barrier. Protect buffer reuse only when another iteration runs.
        if flux.count("__syncthreads();") != 1:
            raise RuntimeError("NSSL flux barrier changed")
        flux = flux.replace("__syncthreads();",
                            "const int more = __syncthreads_or(step + 1 < substeps);")
        return start + """const int my_level = k;
    for (int step = 0; ; ++step) {
        const int k = step < substeps ? my_level : nz;""" + flux + """
        if (!more) break;
        __syncthreads();
    }

    if (k < nz)"""

    source, loops = re.subn(pattern, substeps, source, flags=re.S)
    if cleared != 5 or loops != 5:
        raise RuntimeError("NSSL shallow fallout control flow changed")
    return source


def _registry_fall(source, width, height, *, diagnostic=False):
    """Supply each parallel fallout solver with its gathered input words.

    On a regular step with predicted CCN and no KF, gather consists solely
    of these copies and density products. Keep the seven Registry mass
    fields immutable. Every workspace word is written even for a dry block
    or a column with a zero maximum speed inside an active block.
    """
    def once(text, old, new):
        if text.count(old) != 1:
            raise RuntimeError(f"NSSL Registry fallout layout changed at {old!r}")
        return text.replace(old, new)

    for name, mass, number, local in (
        ("cloud", "qc", "qndrop", "cloud"),
        ("rain", "qr", "qnr", "rain"),
        ("ice", "qi", "qni", "ice"),
        ("snow", "qs", "qns", "snow"),
        ("dense_frozen", "qx", "qnx", "graupel"),
    ):
        dense = name == "dense_frozen"
        suffix = "cached" if dense else "impl"
        sig = f"void nssl2_{name}_sediment_parallel_{suffix}(\n"
        start = source.index(sig)
        end = source.index("\n}", start)
        body = once(source[start:end], sig, sig + "    float qm, float qn, float qvol,\n")
        body = once(body, f"{local} = {mass}[idx];", f"{local} = qm;")
        body = once(body, f"number = {number}[idx];", "number = qn;")
        if dense:
            body = once(body, "volume = qvolx[idx];", "volume = qvol;")
        zero = "    if (maximum_courant_rate == 0.0f) {"
        body = once(body, zero, zero + f"""
        if (k < nz) {{
            const size_t idx = IDX3(k, j, i);
            {mass}[idx] = qm;
            {number}[idx] = qn;
            {"qvolx[idx] = qvol;" if dense else ""}
        }}""")
        # The level is the only part of the index that moves. The
        # contiguous horizontal address is already known to this lane.
        body = body.replace("IDX3(k, j, i)", "(size_t)k * ny * nx + column")
        body = once(body, "    const int j = column / nx;\n    const int i = column - j * nx;\n", "")
        source = source[:start] + body + source[end:]

    start = source.index('extern "C" __global__ void nssl2_sediment_all_parallel_64(')
    end = source.index("\n}", start)
    entry = source[start:end]
    dispatch = entry[entry.index("    if (category == 0) {"):]
    if dispatch.count("            air_density,") != 6:
        raise RuntimeError("NSSL sedimentation categories changed")
    dispatch = dispatch.replace("            air_density,", "            qm, qn, qvol, air_density,")
    header = entry[:entry.index("    // Each 64-thread block")]
    fields = ("qv", "qc", "qr", "qi", "qs", "qg", "qh",
              "nc", "nr", "ni", "ns", "ng", "nh", "nn", "vg", "vh")
    params = "".join(f"    const float* __restrict__ {field},\n" for field in fields)
    header = once(header, "    const float* air_density,", params + "    const float* air_density,")
    # The unused row of levels in the last group checks the same bounds
    # as the original four-column dispatch. A seventh grid row handles
    # vapor and CCN linearly since those two fields have no fallout.
    # The Registry supplies number per kg. Reuse the ordinary fixed-coefficient
    # branch, including the subtraction before the density multiplication.
    ccn = "nn[idx] * air_density[idx]"
    if diagnostic:
        begin = source.index("float ccn_number = predicted_ccn")
        begin = source.index("#else", begin)
        expression = source[begin + len("#else"):source.index("#endif", begin)].strip()
        if not expression.startswith(": (") or not expression.endswith(" - qndrop[idx]) * rho;"):
            raise RuntimeError("NSSL diagnostic CCN gather changed")
        ccn = expression[1:-1].strip().replace("qndrop[idx]", "nc[idx]").replace("rho", "air_density[idx]")
    gather = f"""
    if (category == 6) {{
        const int idx = (blockIdx.x * {height} + threadIdx.y) * {width} + threadIdx.x;
        if (idx < n) {{
            state[idx] = qv[idx];
            state[NSSL2_NN*n + idx] = {ccn};
        }}
        return;
    }}
    const int col = blockIdx.x * {width} + threadIdx.x;
    const int level = threadIdx.y;
    const int species = category == 5 ? NSSL2_QC : NSSL2_QR + category;
    const int ix = level*ncol + col;
    const bool valid = col < ncol && level < nz;
    float qm = 0, qn = 0, qvol = 0;
    if (valid) {{
        const float rho = air_density[ix];
        const float* mass = category == 0 ? qr : category == 1 ? qi : category == 2 ? qs :
                            category == 3 ? qg : category == 4 ? qh : qc;
        const float* number = category == 0 ? nr : category == 1 ? ni : category == 2 ? ns :
                              category == 3 ? ng : category == 4 ? nh : nc;
        qm = mass[ix];
        qn = __fmul_rn(number[ix], rho);
        if (category == 3 || category == 4)
            qvol = __fmul_rn((category == 3 ? vg : vh)[ix], rho);
    }}
    const float floor = (species == NSSL2_QR || species >= NSSL2_QG) ? 1.e-12f : 1.e-13f;
    if (!__syncthreads_or(qm > floor)) {{
        if (valid) {{
            state[species*n + ix] = qm;
            state[(species+6)*n + ix] = qn;
            if (category == 3 || category == 4) state[(species+9)*n + ix] = qvol;
            if (!level) (category == 5 ? ignored_accumulator : category_export + category*ncol)[col] = 0.0f;
        }}
        return;
    }}

"""
    source = source[:start] + header + gather + dispatch + source[end:]
    return _without_serial_falls(source) if height > 80 else source


def _active_rates(source):
    """Short-circuit only rate groups with no eligible source or donor."""
    # At entry even normalized trace mass still needs final bounds,
    # restoration of the negative residual and warm ice melting. Bypass
    # only rate assembly, keeping primary ice with a positive gradient.
    start = source.index("    diagnose_warm(s,")
    end = source.index("    // WRF 23187", start)
    source = source[:start] + """    if (s.qc > QC_MIN || s.qr > QR_MIN || s.qi > QI_MIN ||
        s.qs > QS_MIN || s.qg > QD_MIN || s.qh > QD_MIN ||
        (s.temperature < 268.15f && primary_ice_target_m3[idx + (min(idx / ncol + 1, nz - 2) - idx / ncol) * ncol] >
          primary_ice_target_m3[idx < ncol ? idx : idx - ncol])) {
""" + source[start:end] + """    } else {
        s.qv=raw_qv;
    }
""" + source[end:]
    # A snow/ice pair or a dense collector with ice, snow or rain.
    marker = "    diagnose_frozen_collection("
    if source.count(marker) != 1:
        raise RuntimeError("NSSL frozen collection dispatch changed")
    source = source.replace(marker, """    if ((s.qs > QS_MIN && s.qi > QI_MIN) ||
        ((s.qg > QD_MIN || s.qh > QD_MIN) &&
         (s.qi > QI_MIN || s.qs > QS_MIN || s.qr > QR_MIN)))
        diagnose_frozen_collection(""")
    # Preserve both Bigg freezing and collision with cloud ice.
    marker = "    diagnose_rain_freezing("
    if source.count(marker) != 1:
        raise RuntimeError("NSSL freezing dispatch changed")
    source = source.replace(marker, """    if (s.qr > QR_MIN &&
        ((s.temperature - 273.15f) < -5.0f || (s.qi > QI_MIN && s.ni > CXMIN)))
        diagnose_rain_freezing(""")
    # The graupel diameter iteration cannot produce an export unless
    # the cloud collection, temperature and mass tests at its end pass.
    # Wet growth and all changes to qhacw precede this call.
    marker = "        diagnose_graupel_to_hail("
    if source.count(marker) != 1:
        raise RuntimeError("NSSL graupel conversion dispatch changed")
    source = source.replace(marker, """        if (rates.qhacw * dt > QD_MIN && s.temperature < 271.15f &&
                s.qg > 0.1e-3f)
            diagnose_graupel_to_hail(""")
    return source


def _prepare_ice():
    """Produce t0 and t7 together from the original vapor field.

    The caller only uses this form after first-step initialization and
    without cumulus. Fallout reads temperature and leaves vapor alone.
    Reuse the unmodified GS helper functions, including table rounding.
    """
    from gpuwm.core.kernels import module_source, module_source_int_defines

    gs = module_source("nssl2_fused_gs")
    start = gs.index("__device__ __forceinline__ float ice_saturation_mixing_ratio(")
    stop = gs.index("__device__ __forceinline__ void dense_fall_coefficients(", start)
    source = module_source_int_defines("nssl2_prepare", (("NSSL2_INLINE_EXNER", 1),))
    pos = source.index('extern "C" __global__ void nssl2_prepare_theta(')
    source = source[:pos] + gs[start:stop] + source[pos:]
    signature = "const float* pressure, float p0, float rcp"
    last = "    dz[idx] = hi - lo;"
    if source.count(signature) != 1 or source.count(last) != 1:
        raise RuntimeError("NSSL theta preparation layout changed")
    source = source.replace(signature, signature + ", float* target")
    return source.replace(last, last + """
    target[idx] = primary_ice_target(qv[idx], temperature[idx], rho[idx], pressure[idx]);""")


def _supersaturation_after_gs(gs, nucond):
    """Write the NUCOND neighbour snapshot while GS still owns each cell.

    This fast lane binds the layer depth and supersaturation to one array.
    No GS expression uses another cell's depth. Both exits must replace
    their own entry before the following NUCOND launch reads its neighbours.
    Reuse the original liquid table, rounding and saturation helper.
    """
    a = nucond.index("__device__ __forceinline__ int nssl2_sat_index(")
    b = nucond.index("__device__ __forceinline__ float nssl2_dtabqvs(", a)
    c = nucond.index("__device__ __forceinline__ float nssl2_supersaturation_percent(", b)
    d = nucond.index("\n}", c) + 2
    i = gs.index('extern "C" __global__', gs.index("void nssl2_prepare_fused_gs("))
    head = gs[:i] + nucond[a:b] + nucond[c:d] + "\n\n"
    body = gs[i:]
    depth = "    const float* __restrict__ dz,"
    early = "            return;"
    last = "    temperature_k[idx] = temperature_after_rates;"
    if (any(body.count(m) != 1 for m in (depth, early, last))
            or body.count("dz[") != body.count("dz[idx]")):
        raise RuntimeError("Unexpected NSSL GS depth or exit layout")
    body = body.replace(depth, "    float* __restrict__ dz,")
    body = body.replace(early, """            dz[idx] = nssl2_supersaturation_percent(
                full_theta[idx], pressure_pa[idx], exner[idx], fmaxf(raw_qv, 0.0f));
            return;""")
    # Reload the six input residuals just before applying the bounds,
    # after the large set of live source rates has been retired.
    pos = body.index("    // WRF 23658")
    rest = body[pos:]
    for name in ("qc", "qr", "qi", "qs", "qg", "qh"):
        rest = rest.replace("raw_" + name,
                            f"((volatile const float*)state)[{name.upper()} * n + idx]")
    body = body[:pos] + rest
    return head + body.replace(last, last + """
    dz[idx] = nssl2_supersaturation_percent(
        s.theta, pressure_pa[idx], exner[idx], fmaxf(s.qv, 0.0f));""")


def _source(unit, width=1, height=64, *, diagnostic=False):
    from gpuwm.core.kernels import module_source

    if unit == "nssl2_storm":
        from gpuwm.core import nssl2_storm
        return nssl2_storm.source(diagnostic=diagnostic)
    if unit == "nssl2_registry_fall":
        return _registry_fall(_source("nssl2_driver_support", width, height),
                              width, height, diagnostic=diagnostic)
    if unit == "nssl2_gs_supersaturation":
        return _supersaturation_after_gs(
            _source("nssl2_fused_gs"), module_source("nssl2_nucond"))
    if unit == "nssl2_prepare_ice":
        return _prepare_ice()
    if unit == "nssl2_nucond_scatter":
        from gpuwm.core.kernels import module_source_int_defines
        source = module_source_int_defines("nssl2_nucond", (("NSSL2_GRAUPEL_INTERCEPT", 1),))
        return _nucond_scatter_source(source, _source("nssl2_scatter_radii"), diagnostic=diagnostic)
    if unit == "nssl2_scatter_radii":
        return _scatter_source(module_source("nssl2_driver_support"),
                               module_source("nssl2_diagnostics"))
    source = _fall_tables(module_source(unit))
    if unit == "nssl2_fused_gs":
        # At the end of diagnose_rain_freezing the heat budget can only
        # scale rates if freezing_total > QR_MIN and T <= 273.15 K.
        # All collisions and Bigg freezing have already been evaluated.
        gate = "    const float freezing_total = r->qrfrz + r->qiacr + r->qsacr;"
        if source.count(gate) != 1:
            raise RuntimeError("NSSL freezing heat budget changed")
        source = source.replace(gate, gate + """
    if (!(freezing_total > QR_MIN) || s.temperature > 273.15f) return;""")
        # This is after the raw snapshots and before any rate diagnosis.
        marker = "    State s{};"
        if source.count(marker) != 1:
            raise RuntimeError("NSSL GS state initialization changed")
        extra = Path(__file__).with_name("kernels") / "nssl2_clear_cell.cuh"
        source = source.replace(marker, extra.read_text(encoding="utf-8") + "\n" + marker)
        return _active_rates(source)
    if unit == "nssl2_driver_support":
        marker = "    const int category = blockIdx.y;"
        if source.count(marker) != 1:
            raise RuntimeError("NSSL fallout dispatch changed")
        extra = Path(__file__).with_name("kernels") / "nssl2_empty_fall.cuh"
        source = source.replace(marker, marker + "\n" + extra.read_text(encoding="utf-8"))
        # A rate is the maximum of zero and the species' Courant rates.
        # Positive binary32 values have the same ordering as unsigned words.
        # Each warp publishes one maximum. Only one block barrier is needed.
        old = """    rates[k] = maximum_courant_rate;
    __syncthreads();
    for (int stride = 32; stride > 0; stride >>= 1) {
        if (k < stride) rates[k] = fmaxf(rates[k], rates[k + stride]);
        __syncthreads();
    }
    maximum_courant_rate = rates[0];"""
        if source.count(old) != 5:
            raise RuntimeError("NSSL shallow-column reduction changed")
        if width > 1:
            return _coalesced(source, old, width, height)
        return source.replace(old, """#if __CUDA_ARCH__ >= 800
    const unsigned mx = __reduce_max_sync(0xffffffffu, __float_as_uint(maximum_courant_rate));
    if ((k & 31) == 0) rates[k >> 5] = __uint_as_float(mx);
    __syncthreads();
    maximum_courant_rate = fmaxf(rates[0], rates[1]);
#else
""" + old + "\n#endif")
    raise ValueError(unit)


@cuda_cache(maxsize=None)
def kernel(unit, function, height=64, *, windowed=False, fall_width=None):
    """For Registry fallout above 80 levels, fall_width selects columns per block."""
    import cupy as cp

    from gpuwm.certify.kernel_manifest import record_module
    from gpuwm.core.kernels import MODULE_KEY_ROOT, _compile_observed, module_options

    # The module key, CuPy cache and compilation receipt must distinguish
    # diagnostic Registry access from the predicted form.
    compiled_unit = unit
    unit = unit.removesuffix("_diagnostic_ccn")
    diagnostic = compiled_unit != unit
    width = 1
    first = unit == "nssl2_driver_support" and height > 64
    if unit == "nssl2_registry_fall" or first:
        width, height = _fall_layout(height, fall_width)
    elif fall_width is not None:
        raise ValueError("fall_width applies only to Registry fallout")
    elif (function == "nssl2_sediment_all_parallel_64"
          and cp.cuda.Device().compute_capability == "120"):
        width = 4
    source = _source(unit, width, height, diagnostic=diagnostic)
    if first:
        source = _without_serial_falls(source)
    base = {"nssl2_prepare_ice": "nssl2_prepare",
            "nssl2_gs_supersaturation": "nssl2_fused_gs",
            "nssl2_registry_fall": "nssl2_driver_support",
            "nssl2_storm": "nssl2_nucond",
            "nssl2_nucond_scatter": "nssl2_nucond"}.get(unit, unit)
    if windowed:
        from gpuwm.core import nssl2_window
        source = nssl2_window.source(source, function)
        compiled_unit += "_window"
    options = module_options(base)
    if unit == "nssl2_registry_fall" or first:
        # Retain the register cap for both shallow and deep launches.
        options += ("--maxrregcount=40",)
    if base == "nssl2_fused_gs" and cp.cuda.Device().compute_capability == "120":
        # More resident warps outweigh a 264-byte frame on SM 12.0.
        # Do not limit the other kernels or change arithmetic options.
        options += ("--maxrregcount=96",)
    module = cp.RawModule(code=source, options=options)
    key = f"{MODULE_KEY_ROOT}:{compiled_unit}_sparse"
    if height != 64:
        key += f"_k{height}"
    if height > 80:
        key += f"_w{width}"
    _compile_observed(module, key)
    record_module(key, source=source, options=options, module=module)
    launch = module.get_function(function)
    if width == 1:
        return launch

    def level_launch(grid, block, args):
        columns, categories = grid
        launch(((columns + width - 1) // width, categories), (width, height), args)

    return level_launch


def _scatter_source(driver, diagnostics):
    """Inline the graded radius calculation in scatter, before unit conversion.

    Use the slab's original concentrations for all three radii. Rebuilding
    a concentration from a rounded Registry number would change results.
    """
    enum = driver.index("enum Nssl2DriverField")
    start = driver.index('extern "C" __global__ void nssl2_driver_scatter(')
    scatter = driver[start:driver.index("\n}", start)]
    args = ("float* __restrict__ re_cloud, float* __restrict__ re_ice, "
            "float* __restrict__ re_snow, int n,")
    scatter = scatter.replace("int n,", args)
    start = diagnostics.index("void nssl2_effective_radius_concentration(")
    body = diagnostics[diagnostics.index("    float cloud_radius", start):
                       diagnostics.index("\n}", start)]
    for source, slot in (("qc", "QC"), ("qi", "QI"), ("qs", "QS"),
                         ("cloud_number", "NC"), ("ice_number", "NI"),
                         ("snow_number", "NS")):
        body = body.replace(source + "[idx]", f"state[(size_t)NSSL2_{slot} * n + idx]")
    for name in ("cloud", "ice", "snow"):
        end = f"= {name}_radius;"
        if body.count(end) != 1:
            raise RuntimeError(f"NSSL {name} radius store changed")
        body = body.replace(end, f"= {name}_radius * 1.0e6f;")
    return (driver[enum:driver.index("};", enum) + 2] + "\n"
            + scatter + "\n" + body + "\n}\n")


def _nucond_scatter_source(nucond, scatter, *, diagnostic=False):
    """Append the same six-moment radius calculation to both NUCOND exits."""
    fields = ("qv", "qc", "qr", "qi", "qs", "qg", "qh", "qndrop", "qnr",
              "qni", "qns", "qng", "qnh", "qnn", "qvolg", "qvolh")
    # NUCOND already has all of the moments except the hail triplet.
    args = ["float* __restrict__ re_cloud", "float* __restrict__ re_ice",
            "float* __restrict__ re_snow"]
    args.extend(f"float* __restrict__ out_{name}" for name in fields)
    args.extend(f"const float* __restrict__ {name}" for name in ("qh", "qnh", "qvolh"))
    start = nucond.index("void nssl2_nucond_default(")
    end = nucond.index("\n}", start)
    body = nucond[start:end]
    first = body.index("    float* __restrict__ full_theta,")
    body = body[:first] + "    " + ",\n    ".join(args) + ",\n" + body[first:]

    start_radius = scatter.index("    float cloud_radius")
    radii = scatter[start_radius:scatter.index("\n}", start_radius)]
    for slot, name in (("QC", "qc"), ("QI", "qi"), ("QS", "qs"),
                       ("NC", "qndrop"), ("NI", "qni"), ("NS", "qns")):
        radii = radii.replace(f"state[(size_t)NSSL2_{slot} * n + idx]", f"{name}[idx]")
    if "state[" in radii:
        raise RuntimeError("NSSL effective-radius inputs changed")

    # Read the concentration-space outputs before dividing by density.
    # Inactive dry cells return without writing warm workspace fields,
    # but still owe all sixteen exports and the three radii.
    stores = [f"    out_{name}[idx] = {name}[idx]" + (" / rho;" if i >= 7 else ";")
              for i, name in enumerate(fields) if not (diagnostic and name == "qnn")]
    emit = "    {\n" + radii + "\n    }\n" + "\n".join(stores)
    early = "        return;"
    if body.count(early) != 1 or body.count("return;") != 2:
        raise RuntimeError("NSSL NUCOND exit layout changed")
    body = body.replace(early, emit + "\n" + early)
    return nucond[:start] + body + "\n" + emit + nucond[end:]


class NucondScatter:
    """One invocation's optional fused output, also callable as the fallback.

    The coordinator still calls its scatter hook after every successful
    condensation. Only the default hook consumes this opportunity. Other
    hooks get the ordinary separate scatter even with a supplied binding.
    """

    def __init__(self, workspace, registry, radii):
        self.outputs = (*radii, *registry, workspace.field("qh"),
                        workspace.field("qnh"), workspace.field("qvolh"))
        self.done = False

    def launch(self, grid, block, args):
        # launch_nucond supplies predicted_ccn last for this fixed-coefficient ABI.
        unit = "nssl2_nucond_scatter" if args[-1] else "nssl2_nucond_scatter_diagnostic_ccn"
        kernel(unit, "nssl2_nucond_default")(
            grid, block, (*self.outputs, *args))
        self.done = True

    def __call__(self, workspace, density, registry, radii, predicted_ccn):
        if not self.done:
            scatter_microns(workspace, density, registry, radii, predicted_ccn)


def distinct_buffers(*arrays):
    """The runtime has already required contiguous device buffers."""
    spans = sorted((a.data.ptr, a.data.ptr + a.nbytes) for a in arrays)
    return all(left[1] <= right[0] for left, right in zip(spans, spans[1:]))


def scatter_microns(workspace, density, registry, radii, predicted_ccn):
    import numpy as np

    n = density.size
    kernel("nssl2_scatter_radii", "nssl2_driver_scatter")(
        ((n + 255) // 256,), (256,),
        (density, workspace.state, *registry, *radii, np.int32(n), np.int32(predicted_ccn)))
