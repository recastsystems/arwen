"""NTU microphysics (mp_physics=56): the statements that lose or make water, or heat, corrected outside strict numerics.

module_mp_ntu.F of WRF 4.7.1 and 4.8.0 carries each fault below, so does the word-exact transcription in
``kernels/ntu.cu``, and strict numerics (GPUWM_WRF_EXACT=1) compiles exactly that.  A default run compiles the same source
with these edits: :data:`CORRECTIONS` names each one, says what it prevents and holds its text.  An edit whose text is
not found as often as it says stops the build, so a changed transcription cannot silently drop a correction.  (Twice:
once in the level kernels a forecast runs, once in the column form kept for audits.)

``GPUWM_NTU_WITHOUT=NAME[,NAME]`` leaves the named ones out, for comparing a run with and without one of them.
"""
from __future__ import annotations

import os

_AT = "[(K) - (KTS)]"


def _solve(category: str, call: str) -> tuple[str, str, int]:
    head = f"        if (((Q{category}3D{_AT} >= NTU_QSMALL) && (N{category}3D{_AT} >= NTU_NSMALL))) {{\n            {call}("
    return head, f"        if ((Q{category}3D{_AT} >= NTU_QSMALL)) {{\n            {call}(", 2


def _keeps(category: str) -> tuple[str, str, int]:
    return (f"        if (((Q{category}3D{_AT} < NTU_QSMALL) || (N{category}3D{_AT} < NTU_NSMALL))) {{\n",
            f"        if ((Q{category}3D{_AT} < NTU_QSMALL)) {{\n", 2)


_WET_FROM = "            MCORE = (((QH1D * IDT) + QCLIH) + QCLSH);\n"
_WET_TO = "                NHWSH = (QHWSH / (NTU_AMW * NTU_K8));\n            }\n"

#: name -> (what goes wrong without it, ((old text, new text[, how often it occurs]), ...)).  Where the old text is a
#: (first, last) pair, everything from the first through the last is replaced.
CORRECTIONS = {
    "NTU_DRY_FALL": (
        "precipitation falls through the dry air its mixing ratios are per kg of.  WRF weighs the falling water with the "
        "moist air's density after the step's heating, so what the column loses is not what reaches the ground: 2 % of the "
        "rain of 256 real soundings",
        (("    NtuStride RHO={work+2*count+top,stride};\n", "    NtuStride RHO={f3[NTU_F_W+1]+top,stride};  // dry air\n"),)),
    "NTU_KEEPS_ITS_LAST_DROPS": (
        "water whose particles are too few to count after the fallout stays, with the number the scheme's own size relation "
        "gives it.  WRF deletes it",
        (_solve("C", "ntu_solve_afac"), _solve("R", "ntu_solve_afar"), _solve("I", "ntu_solve_afai"),
         _solve("S", "ntu_solve_afas"), _solve("G", "ntu_solve_afag"), _solve("H", "ntu_solve_afah"))),
    "NTU_WATER_WITHOUT_NUMBER_STAYS": (
        "cloud, rain or ice whose particle number the step has brought to zero stays, and gets the number the scheme's own size "
        "relation gives its mass.  WRF turns all of it into vapour at once: up to 1.9 g/kg of rain, in saturated air, which "
        "cools by 4.4 K",
        tuple(_keeps(category) for category in "CRISGH")),
    "NTU_STEP_ENDS_ON_TIME": (
        "a cell whose last cloud or ice evaporates within the step is carried to the end of the step and no further.  WRF goes on "
        "with the length of the last short step, passes the end, and the air keeps a lift it never had: 0.1 K for each 1 m/s of "
        "wind up or down and 10 s too many",
        ((f"            TAIR{_AT} = (TAIR{_AT} + (DTAIR{_AT} * DTS));\n",
          f"            DTS = ntu_fmin(DTS, (DTL - SDTS));\n            TAIR{_AT} = (TAIR{_AT} + (DTAIR{_AT} * DTS));\n", 2),)),
    "NTU_GRAUPEL_GETS_WHAT_IS_GIVEN": (
        "rain that collides with ice, snow or graupel gives graupel what the four of them can give.  WRF hands graupel the "
        "amounts formed before they were limited to what is there, and makes water",
        (("    QGSOUR = (QG1D + ((((((((((QHORG + QNMRG) + QCLIG) + QCLSG) + QINIG) + QINSG) + QRMCG) + QCLIRG) + QCLSRG) + QCLGRG) * DT));\n"
          "    QGSINK = ((((-QMLGR) + QCNGH) + QCLGR) * DT);\n",
          "    {\n"
          "        const float ICE_GAVE = (QRMRI + QCLIR), SNOW_GAVE = (QRMRS + QCLSR), GRAUPEL_GAVE = (QRMRG + QCLGR);\n"
          "        const float IR = (QCLIRG > ICE_GAVE) ? (ICE_GAVE / QCLIRG) : 1.0f;\n"
          "        const float SR = (QCLSRG > SNOW_GAVE) ? (SNOW_GAVE / QCLSRG) : 1.0f;\n"
          "        const float GR = (QCLGRG > GRAUPEL_GAVE) ? (GRAUPEL_GAVE / QCLGRG) : 1.0f;\n"
          "        QCLIRG = ICE_GAVE; NCLIRG = (NCLIRG * IR); VCLIRG = (VCLIRG * IR); ACLIRG = (ACLIRG * IR);\n"
          "        QCLSRG = SNOW_GAVE; NCLSRG = (NCLSRG * SR); VCLSRG = (VCLSRG * SR); ACLSRG = (ACLSRG * SR);\n"
          "        QCLGRG = GRAUPEL_GAVE; NCLGRG = (NCLGRG * GR); VCLGRG = (VCLGRG * GR); ACLGRG = (ACLGRG * GR);\n"
          "    }\n"
          "    // QCLGR leaves graupel and comes back in QCLGRG: only the rain in it, QRMRG, changes what graupel holds\n"
          "    QGSOUR = (QG1D + ((((((((((QHORG + QNMRG) + QCLIG) + QCLSG) + QINIG) + QINSG) + QRMCG) + QCLIRG) + QCLSRG) + QRMRG) * DT));\n"
          "    QGSINK = (((-QMLGR) + QCNGH) * DT);\n"),
         ("        QCNGH = (QCNGH * RATIO);\n        QCLGR = (QCLGR * RATIO);\n", "        QCNGH = (QCNGH * RATIO);\n"))),
    "NTU_HAIL_KEEPS_OR_SHEDS": (
        "the water hail collects freezes on it as far as the heat balance allows and the rest is shed as rain.  In wet growth "
        "WRF gives it to neither, and in dry growth hail keeps the amount formed before cloud and rain were limited",
        (("    DMWDT = (QRMCH + QRMRH);\n", "    DMWDT = (QRMCH + QRMRH);\n    float SHED = 0.0f;  // the part of it that cannot freeze\n"),
         ((_WET_FROM, _WET_TO), "            SHED = ntu_fmin(1.0f, (HHDTT / (XXLF * DMWDT)));\n"),
         ("    QRSOUR = (QR1D + ((((((((QCLCR + QCNCR) - QMLIR) - QMLSR) - QMLGR) - QMLHR) + QHWSH) - QHWML) * DT));\n"
          "    QRSINK = (((((((((QHORG + QNMRG) + QRMRI) + QRMRS) + QRMRG) + QRMRH) + QBKRC) + QIMRSI) + QIMRGI) * DT);\n",
          "    QRSOUR = (QR1D + (((((((QCLCR + QCNCR) - QMLIR) - QMLSR) - QMLGR) - QMLHR) + (SHED * QRMCH)) * DT));\n"
          "    QRSINK = (((((((((QHORG + QNMRG) + QRMRI) + QRMRS) + QRMRG) + ((1.0f - SHED) * QRMRH)) + QBKRC) + QIMRSI) + QIMRGI) * DT);\n"),
         ("    NRSOUR = (NR1D + ((((((((NCNCR + NBKRR) - NMLIR) - NMLSR) - NMLGR) - NMLHR) + NCLCR) + NHWSH) * DT));\n",
          "    {\n"
          "        const float TOOK = (QRMCH + QRMRH), KEPT = (1.0f - SHED);\n"
          "        QHDRM = (KEPT * TOOK);\n"
          "        AHDRM = (DMWDT > 0.0f) ? (((ARMCH + ARMRH) * KEPT) * ntu_fmin(1.0f, (TOOK / DMWDT))) : 0.0f;\n"
          "        QHWSH = (SHED * TOOK);\n"
          "        NHWSH = (QHWSH / (NTU_AMW * NTU_K8));\n"
          "    }\n"
          "    NRSOUR = (NR1D + ((((((((NCNCR + NBKRR) - NMLIR) - NMLSR) - NMLGR) - NMLHR) + NCLCR) + NHWSH) * DT));\n"))),
    "NTU_NO_HEAT_WITHOUT_PHASE_CHANGE": (
        "small raindrops that become cloud droplets take no heat from the air.  WRF cools it as if they had evaporated",
        (("TK1D = (TK1D + ((((((((((((QACCV + QACRC) + QVDVC) + QVDVR)", "TK1D = (TK1D + (((((((((((QACCV + QVDVC) + QVDVR)"),)),
    "NTU_RIMING_ONLY_ADDS_SPLINTERS": (
        "riming makes ice splinters from -8 C up.  WRF tests for 265 K, which is -8.15 C: in the 0.15 K between, the number is "
        "below zero, riming takes crystals away, and their area becomes a value that is not a number",
        (("        FF = ((TC1D + 8.0f) * NTU_THRD);\n", "        FF = ntu_fmax(0.0f, ((TC1D + 8.0f) * NTU_THRD));\n"),)),
    "NTU_GROUND_GETS_ALL": (
        "the step's precipitation (RAINNCV), which the land surface and the climate means take, is all of it, and its snow "
        "(SNOWNCV) has the cloud ice in it, as the totals RAINNC and SNOWNC have.  WRF hands over the raindrops alone: snow, "
        "graupel and hail never reach the land",
        (("+ HAILNCV) + 1.0E-12f));\n",
          "+ HAILNCV) + 1.0E-12f));\n"
          "    RAINNCV = (((((CLODNCV + RAINNCV) + ICENCV) + SNOWNCV) + GRAPNCV) + HAILNCV);\n"
          "    SNOWNCV = (ICENCV + SNOWNCV);\n", 2),)),
}

def _keeps_number(category: str, name: str) -> tuple:
    dry = (f"                    }} else {{\n                        ORA0{_AT} = 40.0f;\n"
           f"                        ORAR{_AT} = NTU_EXPF((-(2.0f * ntu_sq(((ORA0{_AT} * NTU_PI) / 1.8E2f)))));\n"
           f"                        LLM{category}{_AT} = ")
    melting = f"                    if (({category}MLF{_AT} >= NTU_MLIMIT)) {{\n"
    return ((melting, melting + f"                        const float {name} = N{category}3D{_AT};\n", 2),
            (dry, f"                        N{category}3D{_AT} = {name};\n" + dry, 2))


_HAIL = f"                        ZZHH{_AT} = ntu_fmax(NTU_ZXMIN, ((RADH{_AT} * "

#: The same for the reflectivity WRF 4.8.1 added to NTU (``ntu_version = "wrf_481"``).
ECHO_CORRECTIONS = {
    "NTU_ECHO_LEAVES_THE_FORECAST_ALONE": (
        "writing a reflectivity changes nothing in the forecast.  WRF puts the number of melting snow and graupel particles that "
        "the reflectivity works with back into the forecast where it has to bound their size, so a run with more output times can "
        "be another forecast",
        _keeps_number("S", "SNOW_NUMBER") + _keeps_number("G", "GRAUPEL_NUMBER")),
    "NTU_MELTING_HAIL_HAS_AN_ECHO": (
        "melting hail is seen by the radar.  WRF multiplies its echo by a sixth moment that is set to zero and never computed, so "
        "hail with meltwater on it vanishes from the reflectivity",
        ((_HAIL, f"                        RADH{_AT} = (NH3D{_AT} * NTU_EXPF(((NTU_LGAMMAF((AFAH{_AT} + 7.0f)) - "
                 f"NTU_LGAMMAF((AFAH{_AT} + 1.0f))) - (6.0f * NTU_LOGF(LAMH{_AT})))));\n" + _HAIL, 2),)),
    "NTU_ECHO_PER_CUBIC_METRE": (
        "reflectivity is a sum over the particles in a cubic metre of air.  WRF sums the particles of a kilogram: right where air "
        "weighs 1 kg/m3, 5 dB too much where it weighs 0.3",
        ((f"NTU_LOG10F((1.0E18f * ((((ZZHR{_AT}", f"NTU_LOG10F(((1.0E18f * RHO{_AT}) * ((((ZZHR{_AT}", 2),)),
}

WITHOUT_ENV = "GPUWM_NTU_WITHOUT"


def left_out() -> frozenset[str]:
    names = frozenset(n.strip() for n in os.environ.get(WITHOUT_ENV, "").split(",") if n.strip())
    known = CORRECTIONS | ECHO_CORRECTIONS
    if names - known.keys():
        raise ValueError(f"{WITHOUT_ENV} names {sorted(names - known.keys())}; NTU's corrections are {', '.join(known)}")
    return names


def corrections(version: str) -> dict:
    """What a default run of ``ntu_version`` corrects."""
    return CORRECTIONS | ECHO_CORRECTIONS if version == "wrf_481" else CORRECTIONS


def corrected(source: str, without: frozenset[str] | None = None, version: str = "wrf_480") -> str:
    """The composed CUDA source with every correction not named in ``without`` (default: the environment's)."""
    without = left_out() if without is None else without
    for name, (_, edits) in corrections(version).items():
        if name in without:
            continue
        for old, new, *often in edits:
            first, last = old if isinstance(old, tuple) else (old, None)
            if source.count(first) != (often[0] if often else 1):
                raise ValueError(f"{name}: its text is in NTU's source {source.count(first)} times, not {often[0] if often else 1}: {first[:90]!r}")
            if last is None:
                source = source.replace(first, new)
            else:
                start = source.index(first)
                source = source[:start] + new + source[source.index(last, start) + len(last):]
    return source


__all__ = ["CORRECTIONS", "ECHO_CORRECTIONS", "WITHOUT_ENV", "corrected", "corrections", "left_out"]


#: THE BREAKAGE: four searches of the scheme leave their loop from inside it.  Columns of one group that part at such an
#: exit can go on apart, and the address of the kernel's work arrays, kept once for the group, is then moved twice
#: (tools/kernel_lane_exits.py named ntu_level_pre_kernel on compute capability 7.5 to 8.9).  Here each search ends by the
#: loop's own condition.  Every value stays, so strict numerics takes this form too.
LOOP_ENDS = (
    # FIND_RC0
    ('    { const int ntu_hi_i = ITERMAX;\n'
     '    for (I = 1; I <= ntu_hi_i; ++I) {\n'
     '        Y = Y0;\n'
     '        DY = ntu_dyequ(DRC, DWMAS, DMODE, DSTDV);\n'
     '        if ((DY <= 1.E-50)) {\n'
     "            /* PRINT *,'IN FIND_RC0.F DY IS',DY */\n"
     '            /* PRINT *,I,DX,Y,DY,DEXP(DRC),DRC,XAFRC,X1MAFRC,DMODE,DSTDV, C */\n'
     '            NTU_FATAL(NTU_ERR_STOP);\n'
     '        }\n'
     '        DX = (-(Y / DY));\n'
     '        if ((fabs(DX) > 3.E+0)) {\n'
     '            DX = (DX / fabs((DX / (double)(0.4f))));\n'
     '        }\n'
     '        if ((fabs(DX) < (double)(XTOR))) {\n'
     '            RC = (float)(NTU_EXP((DRC + DX)));\n'
     '            RC = ntu_fmin(RC_MAX, ntu_fmax(RC, RC_MIN));\n'
     '            return;\n'
     '        }\n'
     '        Y0 = ntu_yequ((DRC + DX), XAFRC, DWMAS, DMODE, DSTDV);\n'
     '        if (((Y * Y0) < (double)(0.0f))) {\n'
     '            DX = (DX * 5.E-1);\n'
     '            Y0 = ntu_yequ((DRC + DX), XAFRC, DWMAS, DMODE, DSTDV);\n'
     '        }\n'
     '        DRC = (DRC + DX);\n'
     '    } }\n'
     '    RC = (float)(NTU_EXP(DRC));\n'
     '}\n',
     "    // The search ends by the loop's own condition, never from inside it: columns that part at an exit there share the\n"
     '    // address of the work arrays behind it (tools/kernel_lane_exits.py names such a kernel).\n'
     '    bool flat = false, found = false;\n'
     '    { const int ntu_hi_i = ITERMAX;\n'
     '    for (I = 1; I <= ntu_hi_i && !(flat | found); ++I) {\n'
     '        Y = Y0;\n'
     '        DY = ntu_dyequ(DRC, DWMAS, DMODE, DSTDV);\n'
     '        flat = DY <= 1.E-50;\n'
     '        DX = (-(Y / DY));\n'
     '        if ((fabs(DX) > 3.E+0)) {\n'
     '            DX = (DX / fabs((DX / (double)(0.4f))));\n'
     '        }\n'
     '        found = !flat & (fabs(DX) < (double)(XTOR));\n'
     '        if (!(flat | found)) {\n'
     '            Y0 = ntu_yequ((DRC + DX), XAFRC, DWMAS, DMODE, DSTDV);\n'
     '            if (((Y * Y0) < (double)(0.0f))) {\n'
     '                DX = (DX * 5.E-1);\n'
     '                Y0 = ntu_yequ((DRC + DX), XAFRC, DWMAS, DMODE, DSTDV);\n'
     '            }\n'
     '            DRC = (DRC + DX);\n'
     '        }\n'
     '    } }\n'
     '    if (flat) {\n'
     "        /* PRINT *,'IN FIND_RC0.F DY IS',DY */\n"
     '        /* PRINT *,I,DX,Y,DY,DEXP(DRC),DRC,XAFRC,X1MAFRC,DMODE,DSTDV, C */\n'
     '        NTU_FATAL(NTU_ERR_STOP);\n'
     '    }\n'
     '    RC = (float)(NTU_EXP((found ? (DRC + DX) : DRC)));\n'
     '    if (found) {\n'
     '        RC = ntu_fmin(RC_MAX, ntu_fmax(RC, RC_MIN));\n'
     '    }\n'
     '}\n'),
    # GUESS_RC
    ('    for (I = IEND; I >= ntu_hi_i; --I) {\n'
     '        if ((XAFRC >= TBLXA[(I) - (1)])) {\n'
     '            goto L_111;\n'
     '        }\n'
     '    } }\n'
     '    L_111:;\n',
     '    for (I = IEND; I >= ntu_hi_i && !(XAFRC >= TBLXA[(I) - (1)]); --I) {\n'
     '    } }\n'),
    # CFG
    ('    { const int ntu_hi_i = ITMAX;\n'
     '    for (I = 1; I <= ntu_hi_i; ++I) {\n'
     '        AN =',
     '    { const int ntu_hi_i = ITMAX;\n'
     '    bool settled = false;\n'
     '    for (I = 1; I <= ntu_hi_i && !settled; ++I) {\n'
     '        AN ='),
    # CFG
    ('        if ((fabsf((DE1 - 1.0f)) < EPS)) {\n'
     '            goto L_888;\n'
     '        }\n'
     '    } }\n'
     "    NTU_FATAL(NTU_ERR_FATAL); /* 'Warning : ITMAX too small in gcf' */\n"
     '    L_888:;\n',
     '        settled = fabsf((DE1 - 1.0f)) < EPS;\n'
     '    }\n'
     '    if (!settled) {\n'
     "        NTU_FATAL(NTU_ERR_FATAL); /* 'Warning : ITMAX too small in gcf' */\n"
     '    } }\n'),
    # GSER
    ('    { const int ntu_hi_n = ITMAX;\n'
     '    for (N = 1; N <= ntu_hi_n; ++N) {\n',
     '    { const int ntu_hi_n = ITMAX;\n'
     '    bool settled = false;\n'
     '    for (N = 1; N <= ntu_hi_n && !settled; ++N) {\n'),
    # GSER
    ('        if ((fabsf(DE1) < (fabsf(SUMM) * EPS))) {\n'
     '            goto L_777;\n'
     '        }\n'
     '    } }\n'
     "    NTU_FATAL(NTU_ERR_FATAL); /* 'Warning : ITMAX too small in GSER' */\n"
     '    L_777:;\n',
     '        settled = fabsf(DE1) < (fabsf(SUMM) * EPS);\n'
     '    }\n'
     '    if (!settled) {\n'
     "        NTU_FATAL(NTU_ERR_FATAL); /* 'Warning : ITMAX too small in GSER' */\n"
     '    } }\n'),
)


def loops_end_by_their_condition(source: str) -> str:
    for old, new in LOOP_ENDS:
        if source.count(old) != 1:
            raise ValueError(f"NTU's searches: {old[:60]!r} is in the source {source.count(old)} times, not once")
        source = source.replace(old, new)
    return source
