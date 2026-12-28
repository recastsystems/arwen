# SPDX-License-Identifier: Apache-2.0
"""Stable arithmetic shared by the two float32 drag derivatives."""
from string import Template


def guarded(original, replacement):
    return "#ifdef AD_PURE_FP32\n" + replacement.rstrip() + "\n#else\n" + original.rstrip() + "\n#endif\n"


def region(text, start, end, fn):
    a = text.index(start)
    b = text.index(end, a)
    old = text[a:b]
    return text[:a] + guarded(old, fn(old)) + text[b:]


# Express vertical diffusion in increments from the column input. This keeps the
# identity part out of the final subtraction. The top copies the full state at
# levs-1, so its increment includes the difference of the two background levels.
_STEP = Template("""
        ${next}(km1) = ${cur}(km1);
        for (int k = ksrc; k < levs; ++k) {
            const auto lower = (${base}(k-1) - ${base}(k)) + (${cur}(k-1) - ${cur}(k));
            const auto upper = (${base}(k+1) - ${base}(k)) + (${cur}(k+1) - ${cur}(k));
            ${next}(k) = ${cur}(k) + step * (${alo} * lower + ${ahi} * upper);
        }
        ${next}(levs) = ${next}(levs-1) + (${base}(levs-1) - ${base}(levs));
""")


def diffusion_macros(tl):
    # Index the same float32 scratch already allocated by each launch.
    if tl:
        return """
#define OLD(k) scr[((size_t)(A_UOLD+comp) * LP + (k)) * nthr + tid]
#define NEW(k) scr[((size_t)(A_UNEW+comp) * LP + (k)) * nthr + tid]
#define ALO(k) scr[((size_t)A_ADIF * LP + (k)) * nthr + tid]
#define AHI(k) scr[((size_t)A_CDIF * LP + (k)) * nthr + tid]
#define TEND(k) (comp==0 ? pdudt : comp==1 ? pdvdt : pdtdt)[(size_t)((k)-1)*nc+j]
"""
    return """
#define RAW(k) raw[(size_t)((k)-1)*nc+j]
#define CURRENT(k) DIFF_CUR(comp, k)
#define UPDATED(k) DIFF_NADJ(comp, k)
#define OLD(k) S1(A_UOLD+comp, k)
#define NEW(k) S1(A_UNEW+comp, k)
#define ALO(k) ADIF(k)
#define AHI(k) CDIF(k)
#define TEND(k) (comp==0 ? L_PDUDT(k) : comp==1 ? L_PDVDT(k) : L_PDTDT(k))
"""


def step(passive=False):
    if passive:
        return _STEP.substitute(base="RAW", cur="CURRENT", next="UPDATED",
                                alo="ALO(k).v", ahi="AHI(k).v")
    return _STEP.substitute(base="BASE", cur="OLD", next="NEW", alo="ALO(k)", ahi="AHI(k)")


def diffusion(tl):
    common = diffusion_macros(tl) + """
#define BASE(k) input[(size_t)((k)-1)*nc+j]
        for (int comp = 0; comp < 3; ++comp) {
            const auto input = comp==0 ? um : comp==1 ? vm : tm;
"""
    tail = """        }
#undef RAW
#undef CURRENT
#undef UPDATED
#undef BASE
#undef OLD
#undef NEW
#undef ALO
#undef AHI
#undef TEND
"""
    if tl:
        return common + """            const auto step = comp==2 ? dtdif * k_.iPr_ktgw : dtdif;
            for (int k = km1; k <= levs; ++k) OLD(k) = ad_t(TEND(k)) * dtp;
            for (int ist = 0; ist < nstab; ++ist) {
""" + step() + """                for (int k = ksrc; k <= levs; ++k) OLD(k) = NEW(k);
            }
""" + tail
    # Checkpoint each component separately so even a long subcycled column
    # needs at most one step's operation tape. Keep eight passive snapshots.
    return common + """
            const auto raw = comp==0 ? _ad_v_um : comp==1 ? _ad_v_vm : _ad_v_tm;
            const auto step = comp==2 ? dtdif_v * KC_IPR_KTGW : dtdif_v;
            const int dstep = 1 + (nstab - 1) / 8;
            auto advance = [&]() {
""" + step(True) + """
                for (int k = ksrc; k <= levs; ++k) DIFF_CUR(comp, k) = DIFF_NADJ(comp, k);
            };
            for (int k = km1; k <= levs; ++k) DIFF_CUR(comp,k) = TEND(k).v * dtp;
            for (int ist = 0; ist < nstab; ++ist) {
                if (ist % dstep == 0)
                    for (int k = km1; k <= levs; ++k) DIFF_CKPT(ist/dstep,comp,k) = DIFF_CUR(comp,k);
                advance();
            }
""" + tail


def reverse_diffusion():
    return diffusion_macros(False) + """
#define BASE(k) input[(size_t)((k)-1)*nc+j]
        for (int comp = 0; comp < 3; ++comp) {
            const auto input = comp==0 ? um : comp==1 ? vm : tm;
            const auto raw = comp==0 ? _ad_v_um : comp==1 ? _ad_v_vm : _ad_v_tm;
            const auto step = comp==2 ? dtdif_v * KC_IPR_KTGW : dtdif_v;
            const int dstep = 1 + (nstab - 1) / 8;
            for (int ist = nstab-1; ist >= 0; --ist) {
                const int slot = ist/dstep;
                for (int k = km1; k <= levs; ++k) DIFF_CUR(comp,k) = DIFF_CKPT(slot,comp,k);
                for (int r = slot*dstep; r < ist; ++r) {
""" + step(True) + """
                    for (int k = ksrc; k <= levs; ++k) DIFF_CUR(comp,k) = DIFF_NADJ(comp,k);
                }
                for (int k = km1; k <= levs; ++k)
                    OLD(k) = drag_ad_ckpt::ckpt_var(_ad_tape, DIFF_CUR(comp,k));
""" + step() + """
                for (int k = km1; k <= levs; ++k) _ad_tape.seed(NEW(k).idx, DIFF_ADJ(comp,k));
                drag_ad_ckpt::sweep_to(_ad_tape, mark3a, _ad_grad_inputs, _ad_use_atomic == 1, _local_peak);
                for (int k = km1; k <= levs; ++k)
                    DIFF_ADJ(comp,k) = drag_ad_ckpt::read_adj(_ad_tape, OLD(k).idx);
                _ad_tape.n_nodes = mark3a;
            }
            for (int k = km1; k <= levs; ++k) {
                const ad_t increment = TEND(k) * dtp;
                _ad_tape.seed(increment.idx, DIFF_ADJ(comp,k));
            }
            drag_ad_ckpt::sweep_to(_ad_tape, mark3a, _ad_grad_inputs, _ad_use_atomic == 1, _local_peak);
            _ad_tape.n_nodes = mark3a;
        }
#undef RAW
#undef CURRENT
#undef UPDATED
#undef BASE
#undef OLD
#undef NEW
#undef ALO
#undef AHI
#undef TEND
"""


def final_increments(text, tl):
    def scratch(field, offset):
        return (f"scr[((size_t)(A_{field}OLD) * LP + ({offset})) * nthr + tid]" if tl else f"{field}NEW({offset})")
    def value(field, offset):
        return f"{field}m[(size_t)(({offset}) - 1) * nc + j]"
    for field in "UVT":
        old = scratch(field, "k")
        base = value(field.lower(), "k") if tl else field.lower()+"m[ik]"
        text = text.replace(f"({old} - {base})", old)
        if field != "T":
            shear = scratch(field, "k + 1") + " - " + scratch(field, "k - 1")
            text = text.replace(shear, "(" + value(field.lower(), "k + 1") + " - " +
                                value(field.lower(), "k - 1") + ") + (" + shear + ")")
    return text


def fast_ngw(text, tl):
    if tl:
        start = "        const ad_t ze1d ="
        end = "        for (int k = ksrc; k <= levs - 1; ++k) {\n            ad_t ze2 = rdtp"
        text = region(text, start, end, lambda _: diffusion(True))
        p = text.index(end)
        q = text.index("\n        }", p)
        return text[:p] + guarded(text[p:q], final_increments(text[p:q], True)) + text[q:]
    start = "        for (int k = km2; k <= levs; ++k) {\n            DIFF_U0"
    end = "        // PHASE 3c FORWARD"
    text = region(text, start, end, lambda _: diffusion(False))
    p = text.index("        for (int k = ksrc; k <= levs - 1; ++k)", text.index(end))
    q = text.index("        __syncwarp", p)
    text = text[:p] + guarded(text[p:q], final_increments(text[p:q], False)) + text[q:]
    return region(text, "        for (int k = ksrc; k <= levs - 1; ++k) {\n            DIFF_GC",
                  "        // PHASE 3a REVERSE", lambda _: reverse_diffusion())

# Each difference is evaluated as a small local expression before narrowing.
# Forward mode follows the incoming direction. Reverse mode records the same
# expression's automatically differentiated partials on the existing float tape.
_THERMAL = {
    "richardson": (("t0", "q0", "z0", "t1", "q1", "z1", "du", "dv"), ("g", "cp", "fv", "rcl", "dw2min"),
                   """const auto rdz = g / (z1 - z0);
    const auto dw2 = rcl * (du*du + dv*dv);
    const auto shear = (dw2 > dw2min ? dw2 : A(dw2min)) * rdz*rdz;
    const auto jump = t1*(1. + fv*q1) - t0*(1. + fv*q0);
    return (2.*g / (t0+t1)) * (g/cp + rdz*jump) / shear;"""),
    "stratification": (("t0", "q0", "e0", "t1", "q1", "e1", "depth"), ("g", "fv"),
                       """const auto a = (t0/e0)*(1. + fv*q0);
    const auto b = (t1/e1)*(1. + fv*q1);
    return (2.*g / depth) * (b-a)/(b+a);"""),
    "breaking_height": (("ri", "speed", "bn"), (),
                        """const auto c = 2. + 1./sqrt(ri);
    return speed * (2.*sqrt(c)-c) / bn;"""),
}


def thermal_helpers(tl):
    out = []
    for name, (active, passive, body) in _THERMAL.items():
        args = ", ".join([f"A {x}" for x in active] + [f"double {x}" for x in passive])
        out.append(f"template<class A> __device__ __forceinline__ A {name}_expr({args}) {{\n    {body}\n}}")
        args = ", ".join([f"ad_t {x}" for x in active] + [f"ad_scalar_t {x}" for x in passive])
        out.append(f"__device__ __forceinline__ ad_t {name}({args}) {{")
        if tl:
            params = [f"ad::Dual<double>({x})" for x in active] + list(passive)
            out.append(f"    return ad_t({name}_expr({', '.join(params)}));")
        else:
            def expr(seed):
                args = [f"ad::Dual<double>({x}.v, {int(x == seed)}.)" for x in active] + list(passive)
                return f"{name}_expr({', '.join(args)})"
            out.append("    ad_t result(0.f);")
            for x in active:
                out.append(f"    const auto partial_{x} = {expr(x)};")
                out.append(f"    result = ad::rev_binary(result, {x}, float(partial_{x}.v), 1.f, float(partial_{x}.d));")
            out.append("    return result;")
        out.append("}")
    return "#ifdef AD_PURE_FP32\n" + "\n".join(out) + "\n#endif\n"


def fast_psl(text, tl):
    helper = text.index("struct NgwConst")
    text = text[:helper] + thermal_helpers(tl) + "\n" + text[helper:]

    def arg(field, k):
        return f"{field}[(size_t)(({k})-1)*nc+c]"

    def layer(levels, fields):
        return [arg(field, k) for k in levels for field in fields]

    def call(name, args):
        return f"{name}({', '.join(args)})"

    def const(name):
        return f"{name}.v" if tl else name

    def theta(k):
        # Compare temperatures directly, as the forward does. A passive branch
        # does not require placing either expression on the reverse tape.
        def value(field):
            return arg(field, k) + ".v" if tl else arg("_ad_v_" + field, k)

        return (f"((double({value('t1')}) / {value('prslk')}) * "
                f"(1. + double({const('fv')}) * {value('q1')}))")

    adjacent = ("k", "k+1")
    temperatures = ("t1", "q1", "prslk")
    stability_constants = [const(k) for k in ("g", "cp", "fv", "rcl", "dw2min")]
    ri = call("richardson", layer(adjacent, ("t1", "q1", "phil")) + ["tem1", "tem2"] + stability_constants)
    geopotential_depth = f"({arg('phil', 'k+1')} - {arg('phil', 'k')})"
    b2 = call("stratification", layer(adjacent, temperatures) + [geopotential_depth,
                                                                 f"{const('g')}*{const('g')}", const("fv")])
    short = call("stratification", layer(("kts", "kpbl2"), temperatures) + ["hpbl2", const("g"), const("fv")])
    # These intermediates were only consumed by the replaced expressions.
    # Leaving them on the reverse tape would cost a node for each operation.
    old_intermediates = ("const ad_t ti =", "const ad_t govrth =", "const ad_t temc =",
                         "const ad_t shr2 = fmaxr(dw2,", "const ad_t dw2 = rcl", "const ad_t bvf2 = g *",
                         "const ad_t rdz = R(1.) / (P_ZL", "const ad_t rdz = ((ad_t)(1.)) / ((phil",
                         "P_VTJ(k) = vtj;", "P_VTK(k) = vtj /")
    lines = text.splitlines(keepends=True)
    substitutions = 0
    for i, line in enumerate(lines):
        if line.lstrip().startswith(old_intermediates):
            lines[i] = "#ifndef AD_PURE_FP32\n" + line + "#endif\n"
            continue
        if "fmaxr(bvf2 / shr2, rimin)" in line:
            new = line.replace("bvf2 / shr2", ri)
        elif "ad_t b2 =" in line and ("P_VTK" in line or "prslk" in line):
            new = f"{line.split(' = ')[0]} = {b2};"
        elif "const ad_t XNBV =" in line:
            new = f"{line.split(' = ')[0]} = sqrt({short});"
        elif "if (" in line and "br1[" in line and ("P_VTK(kpbl2)" in line or "prslk[" in line):
            new = f"{line.split(' && ')[0]} && {theta('kpbl2')} > {theta('kts')}) {{"
        elif "hd = " in line and "sqrt(temc)" in line:
            speed = "scr[((size_t)(2) * LP + (k)) * nthr + tid]" if tl else "VELCO(k)"
            ri_k = "scr[((size_t)(0) * LP + (k)) * nthr + tid]" if tl else "USQJ(k)"
            new = f"{line.split('hd = ')[0]}hd = breaking_height({ri_k}, {speed}, brvf);"
        else:
            continue
        lines[i] = guarded(line, new)
        substitutions += 1
    if substitutions != 5:
        raise ValueError("expected five orographic stability expressions in the generated drag kernel")
    return "".join(lines)


def fast_tl_stress(text):
    # Use the identical weighted boundary flux sum as the reverse tape.
    meso = text.index("                    ad_t dtfac_meso =")
    start = text.rindex("                for (int k", 0, meso)
    weights = "                ad_t flux_sum(0.f), prev_ls_weight(0.f), prev_bl_weight(0.f);"
    text = text[:start] + f"#ifdef AD_PURE_FP32\n{weights}\n#endif\n" + text[start:]
    start = text.index("                    dusfc_c = dusfc_c + scr[")
    end = text.index("                dusfc_c = -(invgrcs)", start)
    original = text[start:end]
    new = """                    const ad_t cap = k >= lcap ? factop : ad_t(1.f);
                    const ad_t ls_weight = cap * dtfac_meso;
                    flux_sum += scr[((size_t)3 * LP + k)*nthr+tid] * (prev_ls_weight-ls_weight)
                              + scr[((size_t)4 * LP + k)*nthr+tid] * (prev_bl_weight-cap);
                    prev_ls_weight = ls_weight;
                    prev_bl_weight = cap;
                }
                flux_sum += scr[((size_t)3*LP+km+1)*nthr+tid]*prev_ls_weight
                          + scr[((size_t)4*LP+km+1)*nthr+tid]*prev_bl_weight;
                const ad_t stress = csg*dtfac*ls_taper*(ad_t(1.f)-rstoch)*flux_sum;
                dusfc_c += xn*stress;
                dvsfc_c += yn*stress;
"""
    return text[:start] + guarded(original, new) + text[end:]
