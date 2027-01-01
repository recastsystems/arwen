// The Shin-Hong column (bl_pbl_physics = 11) in four passes instead of forty.
// Compiled only behind kernels/shinhong_480.cu, whose helpers and argument lists it uses, by gpuwm/core/shinhong_storm.py,
// which sets SHINHONG_481 to 1 for WRF 4.8.1 and 0 for 4.8.0. It serves the nonlocal column without stratocumulus mixing,
// dissipation heating, a terrain wind correction or ocean currents, and writes the words of shinhong480_column. Working
// storage: slots 0 to 17 of the column workspace.
// Specialization for SH8_NONLOCAL only, no topography or ocean currents.
__device__ __forceinline__
void shinhong480_one_pass_body(SH8_PARAMS) {
    int col = col0 + blockDim.x * blockIdx.x + threadIdx.x;
    int st = ny * nx;
    if (col >= st || nz > SHINHONG_KMAX) return;
    real *wsb = SHWS_LANE_BASE(ws, wskp);
    const int kte = nz;
    const int klpbl = kte;
    (void)flags; (void)rthraten; (void)uoce; (void)voce;

    // Parameters (:79-130).
    const real xkzminm = 0.1f, xkzminh = 0.01f, xkzmax = 1000.0f;
    const real rimin = -100.0f, rlam = 30.0f, prmin = 0.25f, prmax = 4.0f;
    const real brcr_ub = 0.0f, brcr_sb = 0.25f, cori = 1.0e-4f;
    const real afac = 6.8f, bfac = 6.8f;
    const real phifac = 8.0f, sfcfrac = 0.1f;
    const real d1 = 0.02f, d2 = 0.05f, d3 = 0.001f;
    const real h1 = 0.333333f, h2 = 0.666666f;
    const real zfmin = 1.0e-8f, aphi5 = 5.0f, aphi16 = 16.0f;
    const real tmin = 1.0e-2f, gamcrt = 3.0f, gamcrq = 2.0e-3f;
    const real qci_cr = 0.01e-3f;
    const real mltop = 1.0f, sfcfracn1 = 0.075f, entfracn1 = 0.87f;
    const real fent = 2.0f, cent = -0.2f, nlfrac = 0.7f;
    const real a11 = 1.0f, a12 = -1.15f;
    const real epsq2l = 0.01f, c_1 = 1.0f, gamcre = 0.224f;
    // The driver's constants (module_model_constants, float32 forming).
    const real karman = 0.4f, ep1 = RV / RD - 1.0f;
    // BEP off (flag_bep false): bepswitch = 0, a_* = b_* = 0, sfk = vlk = 1
    // (:395-410).  The arithmetic that reads them is spelled as WRF spells it.
    const real bepswitch = 0.0f, bep0 = 0.0f, bep1 = 1.0f;

    ShCol thx  = SHWS_AT(wsb, 0, wskp);
    ShCol thvx = SHWS_AT(wsb, 1, wskp);
    ShCol zq   = SHWS_AT(wsb, 2, wskp);
    ShCol za   = SHWS_AT(wsb, 3, wskp);
    // Only the normalized upper bands and forward RHS survive each row.
    ShCol ht = SHWS_AT(wsb, 4, wskp), ft = SHWS_AT(wsb, 5, wskp);
    ShCol hq = SHWS_AT(wsb, 6, wskp), fq = SHWS_AT(wsb, 7, wskp);
    ShCol fc = SHWS_AT(wsb, 8, wskp), fi = SHWS_AT(wsb, 9, wskp);
    ShCol hm = SHWS_AT(wsb, 10, wskp), fu = SHWS_AT(wsb, 11, wskp);
    ShCol fv = SHWS_AT(wsb, 12, wskp);
    ShCol mfk = SHWS_AT(wsb, 13, wskp), qfxk = SHWS_AT(wsb, 14, wskp);
    ShCol ufxk = SHWS_AT(wsb, 15, wskp), vfxk = SHWS_AT(wsb, 16, wskp);

    const real psfcv = psfc[col], zntv = znt[col], ustv = ust[col];
    const real hfxv = hfx[col], qfxv = qfx[col], wspdv = wspd[col];
    const real brv = br[col], psimv = psim[col], psihv = psih[col];
    const real xlandv = xland[col], corfv = corf[col];
    const real u10v = u10[col], v10v = v10[col];
    const real uoxl = 0.0f, voxl = 0.0f;
    const real ctopov = 1.0f, ctopo2v = 1.0f;
    const real cont = CP / G;
    const real conpr = bfac * karman * sfcfrac;

    // The potential temperature round trip is shared by all later passes.
    real height = 0.0f;
    zq[1] = height;
    #pragma unroll 2
    for (int k = 1; k <= kte; ++k) {
        real tvcon = 1.0f + ep1 * SH_QVX(k);
        real th = SH_THX(k);
        thx[k] = th;
        thvx[k] = __fmul_rn(th, tvcon);
        real next = SH_DZ8W(k) + height;
        zq[k + 1] = next;
        za[k] = __fmul_rn(0.5f, height + next);
        height = next;
    }
    real tvcon = 1.0f + ep1 * SH_QVX(1);         // :387-391
    real rhox = psfcv / (RD * SH_TX(1) * tvcon);
    real govrth = G / thx[1];
    const real dxy = dx;

    // :440-449 zero exch_h/exch_m; levels 2..kte are rewritten below
    // (exch_hx(k+1) = xkzh(k), k = 1..kte-1), so only level 1 is stored.
    SH_G(exch_h, 1) = 0.0f;
    SH_G(exch_m, 1) = 0.0f;
    // :450-453 wspd1 = sqrt((u-uox)^2 + (v-vox)^2) + 1e-9
    real wspd1 = sqrtf((SH_UX(1) - uoxl) * (SH_UX(1) - uoxl)
                       + (SH_VX(1) - voxl) * (SH_VX(1) - voxl)) + 1.0e-9f;
    real dt2 = 2.0f * dt;
    real rdt = 1.0f / dt2;

    real hgamu = 0.0f, hgamv = 0.0f, delta = 0.0f, delta_sh = 0.0f;
    real wstar3 = 0.0f, wstar3_2 = 0.0f, hfxpbl_sh = 0.0f;
    real efxpbl = 0.0f, epshol = 0.0f, deltaoh = 0.0f, entfrac = 0.0f;
    real cslen = 0.0f;
    // :505-513 el_pbl = 0; the always-on TKE chain rewrites k >= 2.
    SH_G(el, 1) = 0.0f;

    real we = 0.0f, hgamt = 0.0f, hgamq = 0.0f, wscale = 0.0f;   // :534-549
    int kpbl = 1;
    real hpbl = zq[1];
    real zl1 = za[1];
    real thermal = thvx[1];
    bool pblflg = true;
    bool sfcflg = true;
    real sflux = __fdiv_rn(hfxv / rhox, CP) + qfxv / rhox * ep1 * thx[1];
    // br > 0 compared in double from the word's bits, shinhong.cu's sh_f2d.
    if (sh_f2d(brv) > 0.0)
        sfcflg = false;

    // ---- first guess of the PBL height (:550-575) ----
    bool stable = false;
    real brup = brv;
    real brcr = brcr_ub;
    real brdn = 0.0f;
    for (int k = 2; k <= klpbl && !stable; ++k) {
        brdn = brup;
        real spdk2 = sh8_maxc(SH_UX(k) * SH_UX(k) + SH_VX(k) * SH_VX(k),
                             1.0f);
        brup = (thvx[k] - thermal) * (G * za[k] / thvx[1]) / spdk2;
        kpbl = k;
        stable = brup > brcr;
    }
    {
        int k = kpbl;
        real brint;
        if (brdn >= brcr) brint = 0.0f;
        else if (brup <= brcr) brint = 1.0f;
        else brint = (brcr - brdn) / (brup - brdn);
        hpbl = za[k - 1] + brint * (za[k] - za[k - 1]);
        if (hpbl < zq[2]) kpbl = 1;
        if (kpbl <= 1) pblflg = false;
    }

    // ---- surface-layer scales (:576-603) ----
    real zol1 = sh8_maxc(brv * psimv * psimv / psihv, rimin);
    if (sfcflg) zol1 = sh8_minc(zol1, -zfmin);
    else zol1 = sh8_maxc(zol1, zfmin);
    real hol1 = zol1 * hpbl / zl1 * sfcfrac;
    epshol = hol1;
    real phim, phih, wstar;
    if (sfcflg) {
        phim = gfk_pow(1.0f - aphi16 * hol1, -1.0f / 4.0f);
        phih = gfk_pow(1.0f - aphi16 * hol1, -1.0f / 2.0f);
        real bfx0 = sh8_maxc(sflux, 0.0f);
        wstar3 = govrth * bfx0 * hpbl;
        wstar = gfk_pow(wstar3, h1);
    } else {
        phim = 1.0f + aphi5 * hol1;
        phih = phim;
        wstar = 0.0f;
        wstar3 = 0.0f;
    }
    real ust3 = gfk_pow(ustv, 3.0f);
    wscale = gfk_pow(ust3 + phifac * karman * wstar3 * 0.5f, h1);
    wscale = sh8_min(wscale, ustv * aphi16);
    wscale = sh8_max(wscale, __fdiv_rn(ustv, aphi5));

    // ---- countergradient terms (:604-622) ----
    if (sfcflg && sflux > 0.0f) {
        real gamfac = bfac / rhox / wscale;
        hgamt = sh8_minc(__fdiv_rn(gamfac * hfxv, CP), gamcrt);
        hgamq = sh8_minc(gamfac * qfxv, gamcrq);
        real vpert = __fdiv_rn((hgamt + ep1 * thx[1] * hgamq), bfac) * afac;
        thermal = thermal + sh8_maxc(vpert, 0.0f)
                * sh8_minc(za[1] / (sfcfrac * hpbl), 1.0f);
        hgamq = sh8_maxc(hgamq, 0.0f);
        real brint = -15.9f * ustv * ustv / wspdv * wstar3
                   / gfk_pow(wscale, 4.0f);
        hgamu = brint * SH_UX(1);
        hgamv = brint * SH_VX(1);
    } else {
        pblflg = false;
    }

    // ---- enhance the PBL height by the thermal excess (:623-646) ----
    if (pblflg) {
        kpbl = 1;
        hpbl = zq[1];
        stable = false;
        brup = brv;
        brcr = brcr_ub;
    }
    for (int k = 2; k <= klpbl && !stable && pblflg; ++k) {
        brdn = brup;
        real spdk2 = sh8_maxc(SH_UX(k) * SH_UX(k) + SH_VX(k) * SH_VX(k),
                             1.0f);
        brup = (thvx[k] - thermal) * (G * za[k] / thvx[1]) / spdk2;
        kpbl = k;
        stable = brup > brcr;
    }
    if (pblflg) {                                // :669-691
        int k = kpbl;
        real brint;
        if (brdn >= brcr) brint = 0.0f;
        else if (brup <= brcr) brint = 1.0f;
        else brint = (brcr - brdn) / (brup - brdn);
        hpbl = za[k - 1] + brint * (za[k] - za[k - 1]);
        if (hpbl < zq[2]) kpbl = 1;
        if (kpbl <= 1) pblflg = false;
        real csfac;
#if SHINHONG_481
        if (fabsf(wstar) > 1.0e-15f) {
#else
        if (wstar != 0.0f) {
#endif
            real uwst = fabsf(ustv / wstar - 0.5f);
            real uwstx = -80.0f * uwst + 14.0f;
#ifdef GPUWM_WRF_EXACT
            csfac = 0.5f * (sh_tanhf(uwstx) + 3.0f);
#else
            csfac = 0.5f * (__double2float_rn(tanh((double)uwstx)) + 3.0f);
#endif
        } else {
            csfac = 1.0f;
        }
        cslen = csfac * hpbl;
    }

    // ---- stable boundary layer (:692-741) ----
    if (!sfcflg && hpbl < zq[2]) {
        brup = brv;
        stable = false;
    } else {
        stable = true;
    }
    real brcr_sbro = 0.0f;
    if (!stable && (xlandv - 1.5f) >= 0.0f) {
        real wspd10 = u10v * u10v + v10v * v10v;
        wspd10 = sqrtf(wspd10);
        real ross = wspd10 / (cori * zntv);
        brcr_sbro = sh8_minc(0.16f * gfk_pow(1.0e-7f * ross, -0.18f), 0.3f);
    }
    if (!stable) {
        if ((xlandv - 1.5f) >= 0.0f) brcr = brcr_sbro;
        else brcr = brcr_sb;
    }
    for (int k = 2; k <= klpbl && !stable; ++k) {
        brdn = brup;
        real spdk2 = sh8_maxc(SH_UX(k) * SH_UX(k) + SH_VX(k) * SH_VX(k),
                             1.0f);
        brup = (thvx[k] - thermal) * (G * za[k] / thvx[1]) / spdk2;
        kpbl = k;
        stable = brup > brcr;
    }
    if (!sfcflg && hpbl < zq[2]) {
        int k = kpbl;
        real brint;
        if (brdn >= brcr) brint = 0.0f;
        else if (brup <= brcr) brint = 1.0f;
        else brint = (brcr - brdn) / (brup - brdn);
        hpbl = za[k - 1] + brint * (za[k] - za[k - 1]);
        if (hpbl < zq[2]) kpbl = 1;
        if (kpbl <= 1) pblflg = false;
    }

    // All three partitions here have column-constant operands.
    real prpbl = 0.0f, qfxpbl = 0.0f, ufxpbl = 0.0f, vfxpbl = 0.0f;
    real pth1 = 0.0f, dzpbl = 0.0f;
    if (pblflg) {
        real pu1 = sh_pu(dxy, cslen);
        real pq1 = sh_pq(dxy, cslen);
        pth1 = sh_pthnl(dxy, cslen);
        dzpbl = za[kpbl] - za[kpbl - 1];
        hgamu = hgamu * pu1;
        hgamv = hgamv * pu1;
        hgamq = hgamq * pq1;
        int k = kpbl - 1;
        // The SCU arm used the same product, so the reference rounds it.
        real wm3 = wstar3 + __fmul_rn(5.0f, ust3);
        real wm2 = gfk_pow(wm3, h2);
        real bfxpbl = __fdiv_rn(-0.15f * thvx[1], G) * wm3 / hpbl;
        real dthvx = sh8_maxc(thvx[k + 1] - thvx[k], tmin);
        we = sh8_max(bfxpbl / dthvx, -sqrtf(wm2));
        prpbl = 1.0f;
        real dqx = sh8_minc(SH_QVX(k + 1) - SH_QVX(k), 0.0f);
        qfxpbl = we * dqx * pq1;
        real dux = SH_UX(k + 1) - SH_UX(k);
        real dvx = SH_VX(k + 1) - SH_VX(k);
        if (dux > tmin)
            ufxpbl = sh8_max(prpbl * we * dux * pu1, -(ustv * ustv));
        else if (dux < -tmin)
            ufxpbl = sh8_min(prpbl * we * dux * pu1, ustv * ustv);
        else
            ufxpbl = 0.0f;
        if (dvx > tmin)
            vfxpbl = sh8_max(prpbl * we * dvx * pu1, -(ustv * ustv));
        else if (dvx < -tmin)
            vfxpbl = sh8_min(prpbl * we * dvx * pu1, ustv * ustv);
        else
            vfxpbl = 0.0f;
        delta_sh = (mltop - entfracn1) * hpbl;
        deltaoh = delta_sh / hpbl;
#if SHINHONG_481
        const real ratio = 1.0f + 5.0f * ust3 / sh8_maxc(wstar3, 1.0e-15f);
        entfrac = cent * fent * sh8_minc(ratio, 2.0f);
#else
        entfrac = cent * fent * sh8_minc(wm3 / wstar3, 2.0f);
#endif
        real delb = govrth * d3 * hpbl;
        delta = sh8_minc(d1 * hpbl + d2 * wm2 / delb, 100.0f);
    }
    // LES profile constants
    real mlfrac = mltop - deltaoh;
    real zfacmf1 = sh8_minc(sh8_maxc(zq[2] / hpbl, zfmin), 1.0f);
    real sfcfracn = sh8_maxc(zfacmf1, sfcfracn1);
    real sflux0 = (a11 + a12 * sfcfracn) * sflux;
    real snlflux0 = nlfrac * sflux0;
    real amf1 = snlflux0 / sfcfracn;
    real amf2 = 0.0f, bmf2 = 0.0f, amf3;
    if (pblflg && sflux > 0.0f) {
        amf2 = -(snlflux0 / (mlfrac - sfcfracn));
        bmf2 = -(mlfrac * amf2);
        amf3 = snlflux0 * entfrac / deltaoh;
    } else {
        amf3 = 0.0f;
    }
    real bmf3 = -(amf3 * mlfrac);
    hfxpbl_sh = amf3 + bmf3;

    // Assemble all three operators at interface k, then immediately
    // eliminate row k. The lower coefficient belongs to the NEXT row.
    real pib = p_interface[col];
    real pit = p_interface[(size_t)st + col];
    real dp = pib - pit;
    real dd = bep1 * dt2 / dp;
    real pk = SH_P2DX(1);
    real uk = SH_UX(1), vk = SH_VX(1), qk = SH_QVX(1);
    real ck = SH_QCX(1), ik = SH_QIX(1);
    real tvk = thvx[1], zak = za[1];
    real at = 1.0f, aq = 1.0f, am;
    real rt = thx[1] - 300.0f
            + __fdiv_rn((1.0f - bepswitch) * hfxv, cont) / dp * dt2;
    real rq = qk + (1.0f - bepswitch) * qfxv * G / dp * dt2;
    real ru, rv;
    {
        real s = wspd1 / wspdv;
        real tau0 = ustv * ustv / wspd1 * rhox * G / dp * dt2 * (s * s);
        real hvalue = sh8_minc(sh8_maxc(1.0f - brv, 0.0f), 1.0f);
        am = 1.0f + tau0 * hvalue + ctopov * tau0 * (1.0f - hvalue);
        am = am - bepswitch * bep0
              * (tau0 * hvalue + ctopov * tau0 * (1.0f - hvalue));
        ru = uk + uoxl * tau0;
        rv = vk + voxl * tau0;
    }
    real lt = 0.0f, lq = 0.0f, lm = 0.0f;
    real ut = 0.0f, uq = 0.0f, um = 0.0f;
    real xt = 0.0f, xq = 0.0f, xc = 0.0f, xi = 0.0f, xu = 0.0f, xv = 0.0f;
    for (int k = 1; k < kte; ++k) {
        const real un = SH_UX(k + 1), vn = SH_VX(k + 1);
        const real qn = SH_QVX(k + 1), cn = SH_QCX(k + 1), inext = SH_QIX(k + 1);
        const real tvn = thvx[k + 1], zan = za[k + 1], ztop = zq[k + 1];
        const real dzc = zan - zak;
        const real pn = SH_P2DX(k + 1);
        const real pin = p_interface[(size_t)(k + 1) * st + col];
        const real dpnext = pit - pin;
        const real dsig = pk - pn;
        const real rdz = 1.0f / dzc;
        const real dn = bep1 * dt2 / dpnext;
        const bool active = pblflg && k < kpbl;
        real km, kh, kq, zfacent = 0.0f;
        if (k < kpbl) {
            real zfac = sh8_minc(sh8_maxc(
                1.0f - (ztop - zl1) / (hpbl - zl1), zfmin), 1.0f);
            real zfac2 = 1.0f - zfac;
            zfacent = gfk_pow(1.0f - zfac, 3.0f);
            real wscalek = gfk_pow(
                ust3 + phifac * karman * wstar3 * (1.0f - zfac), h1);
            real wscalek2 = gfk_pow(phifac * karman * wstar3_2 * zfac, h1);
            real prfac, prfac2, prnumfac;
            if (sfcflg) {
                prfac = conpr;
                prfac2 = 15.9f * (wstar3 + wstar3_2) / ust3
                       / (1.0f + 4.0f * karman * (wstar3 + wstar3_2) / ust3);
                real m = sh8_maxc(ztop - sfcfrac * hpbl, 0.0f);
                prnumfac = -3.0f * (m * m) / (hpbl * hpbl);
            } else {
                prfac = 0.0f;
                prfac2 = 0.0f;
                prnumfac = 0.0f;
                real phim8z = 1.0f + aphi5 * zol1 * ztop / zl1;
                wscalek = ustv / phim8z;
                wscalek = sh8_maxc(wscalek, 0.001f);
            }
            real prnum0 = phih / phim + prfac;
            prnum0 = sh8_maxc(sh8_minc(prnum0, prmax), prmin);
            km = wscalek * karman * ztop * (zfac * zfac)
                    + wscalek2 * karman * (hpbl - ztop) * (zfac2 * zfac2);
            real expfac = gfk_exp(prnumfac);
            real prnum = 1.0f + (prnum0 - 1.0f) * expfac;
            kq = km / prnum * gfk_pow(zfac, 0.0f);   // **(pfac_q-pfac)
            prnum0 = prnum0 / (1.0f + prfac2 * karman * sfcfrac);
            prnum = 1.0f + (prnum0 - 1.0f) * expfac;
            kh = km / prnum;
            km = km + xkzminm;
            kh = kh + xkzminh;
            kq = kq + xkzminh;
            km = sh8_minc(km, xkzmax);
            kh = sh8_minc(kh, xkzmax);
            kq = sh8_minc(kq, xkzmax);
        } else {
            real duk = un - uk;
            real dvk = vn - vk;
            real ss = (duk * duk + dvk * dvk) / (dzc * dzc)
                    + 1.0e-9f;
            real govrthv = G / (0.5f * (tvn + tvk));
            real ri = govrthv * (tvn - tvk) / (ss * dzc);
            if ((ck + ik) > qci_cr && (cn + inext) > qci_cr) {
                real qmean = 0.5f * (qk + qn);
                real tmean = 0.5f * (SH_TX(k) + SH_TX(k + 1));
                real alpha = __fdiv_rn(XLV * qmean, RD) / tmean;
                real chi = __fdiv_rn(__fdiv_rn(XLV * XLV * qmean, CP), RV)
                         / tmean / tmean;
                ri = (1.0f + alpha) * (
                    ri - __fdiv_rn(G * G / ss / tmean, CP)
                    * ((chi - alpha) / (1.0f + chi)));
            }
            real zk = karman * ztop;
            real rlamdz = sh8_minc(sh8_maxc(0.1f * dzc, rlam), 300.0f);
            rlamdz = sh8_min(dzc, rlamdz);
            real tt = zk * rlamdz / (rlamdz + zk);
            real rl2 = tt * tt;
            real dk = rl2 * sqrtf(ss);
            if (ri < 0.0f) {
                ri = sh8_maxc(ri, rimin);
                real sri = sqrtf(-ri);
                km = dk * (1.0f + 8.0f * (-ri) / (1.0f + 1.746f * sri));
                kh = dk * (1.0f + 8.0f * (-ri) / (1.0f + 1.286f * sri));
            } else {
                tt = 1.0f + 5.0f * ri;
                kh = dk / (tt * tt);
                real prnum = 1.0f + 2.1f * ri;
                prnum = sh8_minc(prnum, prmax);
                km = kh * prnum;
            }
            km = km + xkzminm;
            kh = kh + xkzminh;
            km = sh8_minc(km, xkzmax);
            kh = sh8_minc(kh, xkzmax);
            if (pblflg) {
                real t = (ztop - hpbl) / delta;
                real entfac = __fmul_rn(t, t);
                if (entfac < 4.6f) {
                    real klh = kh, klm = km;
                    kh = -(we * dzpbl * gfk_exp(-entfac));
                    kh = sqrtf(kh * klh);
                    kh = sh8_maxc(kh, xkzminh);
                    kh = sh8_minc(kh, xkzmax);
                    km = prpbl * kh;
                    km = sqrtf(km * klm);
                    km = sh8_maxc(km, xkzminm);
                    km = sh8_minc(km, xkzmax);
                }
            }
            // Above the PBL, the moisture adjustment duplicates heat.
            kq = kh;
        }
        SH_G(exch_h, k + 1) = kh;
        SH_G(exch_m, k + 1) = km;

        real temt = dsig * kh * rdz;
        real temq = dsig * kq * rdz;
        real temm = dsig * km * rdz;
        real next_t = thx[k + 1] - 300.0f;
        real next_q = qn, next_u = un, next_v = vn;
        real pthl1, pq1_l, pu1_l;
        if (active) {
            real t = (ztop - hpbl) / delta_sh;
            real entfacmf = sqrtf(t * t);
            real zfacmf = sh8_maxc(ztop / hpbl, zfmin);
            real mf = 0.0f;
            if (zfacmf <= sfcfracn)
                mf = __fmul_rn(amf1, zfacmf);
            else if (zfacmf <= mlfrac)
                mf = amf2 * zfacmf + bmf2;
            mf = mf + hfxpbl_sh * gfk_exp(-entfacmf);

            real hvalue = mf / kh;
            real qvalue = qfxpbl * zfacent / kq;
            real uvalue = ufxpbl * zfacent / km;
            real vvalue = vfxpbl * zfacent / km;
            mfk[k + 1] = hvalue;
            qfxk[k + 1] = qvalue;
            ufxk[k + 1] = uvalue;
            vfxk[k + 1] = vvalue;
            real dsdzt = temt * (-(hvalue * pth1));
            real dsdzq = temq * (-qvalue);
            real dsdzu = temm * (-(hgamu / hpbl) - uvalue);
            real dsdzv = temm * (-(hgamv / hpbl) - vvalue);
            // The original RHS updates each contract once. In particular
            // don't let scheduling split the update to the next v row.
            rt = __fmaf_rn(dd, dsdzt, rt);
            rq = __fmaf_rn(dd, dsdzq, rq);
            ru = __fmaf_rn(dd, dsdzu, ru);
            rv = __fmaf_rn(dd, dsdzv, rv);
            next_t = __fmaf_rn(-dn, dsdzt, next_t);
            next_q = __fmaf_rn(-dn, dsdzq, qn);
            next_u = __fmaf_rn(-dn, dsdzu, un);
            next_v = __fmaf_rn(-dn, dsdzv, vn);

            real zfacdx = 0.2f * hpbl / ztop;
            real delxy_l = dxy * sh8_maxc(zfacdx, 1.0f);
            pthl1 = sh_pthl(delxy_l, hpbl);
            pq1_l = sh_pq(delxy_l, hpbl);
            pu1_l = sh_pu(delxy_l, hpbl);
        }

        // Keep rounded band entries separate from diagonal subtraction.
        // sh8_sweep uses a plain product at row 1 (including signed zero).
        real inv;
        real dst = temt * rdz;
        real upt = -(__fmul_rn(dd, dst) / bep1);
        real lot = -(__fmul_rn(dn, dst) / bep1);
        if (active) {
            upt = __fmul_rn(upt, pthl1);
            lot = __fmul_rn(lot, pthl1);
        }
        at = __fsub_rn(at, upt);
        rt = rt + bep0 * dt2;
        if (k == 1) {
            inv = __fdiv_rn(1.0f, at);
            xt = __fmul_rn(inv, rt);
        } else {
            inv = __fdiv_rn(1.0f, __fmaf_rn(-lt, ut, at));
            xt = __fmul_rn(inv, __fmaf_rn(-lt, xt, rt));
        }
        ht[k] = ut = __fmul_rn(inv, upt);
        ft[k] = xt;
        at = 1.0f - lot;
        lt = lot;

        real dsq = temq * rdz;
        real upq = -(__fmul_rn(dd, dsq) / bep1);
        real loq = -(__fmul_rn(dn, dsq) / bep1);
        if (active) {
            upq = __fmul_rn(upq, pq1_l);
            loq = __fmul_rn(loq, pq1_l);
        }
        aq = __fsub_rn(aq, upq);
        rq = rq + bep0 * dt2;
        if (k == 1) {
            inv = __fdiv_rn(1.0f, aq);
            xq = __fmul_rn(inv, rq);
            xc = __fmul_rn(inv, ck);
            xi = __fmul_rn(inv, ik);
        } else {
            inv = __fdiv_rn(1.0f, __fmaf_rn(-lq, uq, aq));
            xq = __fmul_rn(inv, __fmaf_rn(-lq, xq, rq));
            xc = __fmul_rn(inv, __fmaf_rn(-lq, xc, ck));
            xi = __fmul_rn(inv, __fmaf_rn(-lq, xi, ik));
        }
        hq[k] = uq = __fmul_rn(inv, upq);
        fq[k] = xq;
        fc[k] = xc;
        fi[k] = xi;
        aq = 1.0f - loq;
        lq = loq;

        real dsm = temm * rdz;
        real upm = -(__fmul_rn(dd, dsm) / bep1);
        real lom = -(__fmul_rn(dn, dsm) / bep1);
        if (active) {
            upm = __fmul_rn(upm, pu1_l);
            lom = __fmul_rn(lom, pu1_l);
        }
        am = __fsub_rn(am, upm);
        ru = ru + bep0 * dt2;
        rv = rv + bep0 * dt2;
        if (k == 1) {
            inv = __fdiv_rn(1.0f, am);
            xu = __fmul_rn(inv, ru);
            xv = __fmul_rn(inv, rv);
        } else {
            inv = __fdiv_rn(1.0f, __fmaf_rn(-lm, um, am));
            xu = __fmul_rn(inv, __fmaf_rn(-lm, xu, ru));
            xv = __fmul_rn(inv, __fmaf_rn(-lm, xv, rv));
        }
        hm[k] = um = __fmul_rn(inv, upm);
        fu[k] = xu;
        fv[k] = xv;
        am = 1.0f - lom;
        lm = lom;

        rt = next_t; rq = next_q; ru = next_u; rv = next_v;
        dd = dn; pit = pin; pk = pn;
        uk = un; vk = vn; qk = qn; ck = cn; ik = inext;
        tvk = tvn; zak = zan;
    }
    // Last row has no upper coefficient.
    rt = rt + bep0 * dt2;
    rq = rq + bep0 * dt2;
    ru = ru + bep0 * dt2;
    rv = rv + bep0 * dt2;
    real it = __fdiv_rn(1.0f, __fmaf_rn(-lt, ut, at));
    real iq = __fdiv_rn(1.0f, __fmaf_rn(-lq, uq, aq));
    real im = __fdiv_rn(1.0f, __fmaf_rn(-lm, um, am));
    xt = __fmul_rn(it, __fmaf_rn(-lt, xt, rt));
    xq = __fmul_rn(iq, __fmaf_rn(-lq, xq, rq));
    xc = __fmul_rn(iq, __fmaf_rn(-lq, xc, ck));
    xi = __fmul_rn(iq, __fmaf_rn(-lq, xi, ik));
    xu = __fmul_rn(im, __fmaf_rn(-lm, xu, ru));
    xv = __fmul_rn(im, __fmaf_rn(-lm, xv, rv));

    // ---- 10 m wind (:1331-1336) ----
    u10_out[col] = __fadd_rn(__fmul_rn(ctopo2v, u10v),
                             __fmul_rn(__fsub_rn(1.0f, ctopo2v), SH_UX(1)));
    v10_out[col] = __fadd_rn(__fmul_rn(ctopo2v, v10v),
                             __fmul_rn(__fsub_rn(1.0f, ctopo2v), SH_VX(1)));

    // Back substitute together, recovering tendencies and accumulating
    // fluxes before moving down. Absorb mixlen's ordered q1 integral.
    ShCol hgame = SHWS_AT(wsb, 17, wskp);
    real tf = 0.0f, qf = 0.0f, tvabove = 0.0f;
    real qabove = 0.0f, rootabove = 0.0f, zabove = 0.0f;
    real szq = 0.0f, sq = 0.0f;
    #pragma unroll 2
    for (int k = kte; k >= 1; --k) {
        if (k != kte) {
            real t = ht[k], q = hq[k], m = hm[k];
            xt = __fmaf_rn(-t, xt, ft[k]);
            xq = __fmaf_rn(-q, xq, fq[k]);
            xc = __fmaf_rn(-q, xc, fc[k]);
            xi = __fmaf_rn(-q, xi, fi[k]);
            xu = __fmaf_rn(-m, xu, fu[k]);
            xv = __fmaf_rn(-m, xv, fv[k]);
        }
        real th = thx[k], pi = SH_PI2DX(k);
        real ttend = (xt - th + 300.0f) * rdt * pi;
        real qtend = (xq - SH_QVX(k)) * rdt;
        real utend = (xu - SH_UX(k)) * rdt;
        real vtend = (xv - SH_VX(k)) * rdt;
        real ttnp = 0.0f + ttend;
        SH_G(dtheta, k) = ttnp / pi;
        SH_G(dqv, k) = qtend + 0.0f;
        SH_G(dqc, k) = (xc - SH_QCX(k)) * rdt + 0.0f;
        SH_G(dqi, k) = (xi - SH_QIX(k)) * rdt + 0.0f;
        // The reference also consumes these products in the
        // dissipation branch. Round before adding zero even on underflow.
        SH_G(du, k) = __fadd_rn(0.0f, utend);
        SH_G(dv, k) = __fadd_rn(0.0f, vtend);

        real q2 = __fmul_rn(2.0f, SH_TKEX(k));
        if (pblflg) {
            real thick = SH_DZ8W(k);
            if (k == kte) {
                tf = __fmul_rn(ttend, thick);
                qf = __fmul_rn(qtend, thick);
            } else {
                tf = tf + ttend * thick;
                qf = qf + qtend * thick;
            }
            real tv = tf + qf * ep1 * th;
            if (k < kpbl) {
                real hgame_c = c_1 * 0.2f * 2.5f * (G / thvx[k]) * wstar
                             / sh8_maxc(0.25f * (qabove + q2), 0.01f);
                hgame_c = sh8_minc(hgame_c, gamcre);
                real hg = hgame_c * 0.5f * (tv + tvabove) * hpbl;
                hgame[k] = sh8_maxc(hg, 0.0f);
            }
            tvabove = tv;
        }
        qabove = q2;
        real root = k <= kpbl ? sqrtf(sh8_maxc(q2, 0.0001f)) : 0.0f;
        real zk = zq[k];
        if (k < kte) {
            real qdzl = (rootabove + root) * (zabove - zk);
            szq = (zabove + zk - zq[1] - zq[1]) * qdzl + szq;
            sq = qdzl + sq;
        }
        rootabove = root;
        zabove = zk;
    }
    if (pblflg) {
        int k = min(kpbl - 1, klpbl - 2);
        real top = sh8_maxc(__fmul_rn(2.0f, SH_TKEX(k + 2)), 0.0001f);
        real bottom = sh8_maxc(__fmul_rn(2.0f, SH_TKEX(k)), 0.0001f);
        real dex = 0.25f * (top - bottom);
        efxpbl = we * dex;
    }

    // Mixlen, prodq2 and vdifq setup. Reuse the retired sweep storage.
    ShCol prod = ft, akq = fq, dtoz = fc, zf = fi;
    ShCol cr = fu, cm = fv, rsq2 = ht;
    real akqs = 0.0f;
    const real c_k = 1.0f;
    const real c0 = 0.55f, ceps = 16.6f;
    const real rc02 = 2.0f / (c0 * c0);
    const real qsurface = sh8_maxc(rc02 * ustv * ustv, epsq2l);
    const real elocp = 2.72e6f / CP;

    const real blckdr = 0.0063f, cn = 0.75f, eps1 = 1.0e-12f, epsl = 0.32f;
    const real epsru = 1.0e-7f, epsrs = 1.0e-7f;
    const real el0max = 1000.0f, el0min = 1.0f;
    const real elfc = 0.23f * 0.5f;              // elfc = 0.23*0.5 (:1791)
    const real alph = 0.30f;
    const real beta = 1.0f / 273.0f;             // beta = 1./273. (:1792)
    const real g_qnse = 9.81f;                   // mixlen local g, not the dummy
    const real btg = beta * g_qnse;              // btg = beta*g (:1792)
    const real a1 = 0.659888514560862645f;
    const real a2x = 0.6574209922667784586f;
    const real b1 = 11.87799326209552761f;
    const real b2 = 7.226971804046074028f;
    const real c1 = 0.000830955950095854396f;
    // adnh = 9.*a1*a2x*a2x*(12.*a1+3.*b2)*btg*btg (:1796)
    const real adnh = 9.0f * a1 * a2x * a2x * (12.0f * a1 + 3.0f * b2)
                    * btg * btg;
    // adnm = 18.*a1*a1*a2x*(b2-3.*a2x)*btg (:1797)
    const real adnm = 18.0f * a1 * a1 * a2x * (b2 - 3.0f * a2x) * btg;
    // bdnh = 3.*a2x*(7.*a1+b2)*btg, bdnm = 6.*a1*a1 (:1798)
    const real bdnh = 3.0f * a2x * (7.0f * a1 + b2) * btg;
    const real bdnm = 6.0f * a1 * a1;
    // aeqh, aeqm (:1802-1805)
    const real aeqh = 9.0f * a1 * a2x * a2x * b1 * btg * btg
                    + 9.0f * a1 * a2x * a2x * (12.0f * a1 + 3.0f * b2)
                    * btg * btg;
    const real aeqm = 3.0f * a1 * a2x * b1
                    * (3.0f * a2x + 3.0f * b2 * c1 + 18.0f * a1 * c1 - b2)
                    * btg
                    + 18.0f * a1 * a1 * a2x * (b2 - 3.0f * a2x) * btg;
    // requ = -aeqh/aeqm; epsgm = requ*epsgh (:1809-1810)
    const real requ = -(aeqh / aeqm);
    const real epsgh = 1.0e-9f;
    const real epsgm = requ * epsgh;
    // ubryl/ubry/ubry3 (:1814-1817)
    const real ubryl = (18.0f * requ * a1 * a1 * a2x * b2 * c1 * btg
                        + 9.0f * a1 * a2x * a2x * b2 * btg * btg)
                     / (requ * adnm + adnh);
    const real ubry = (1.0f + epsrs) * ubryl;
    const real ubry3 = 3.0f * ubry;
    // aubh/aubm/bubh/bubm/cubr/rcubr (:1818-1822)
    const real aubh = 27.0f * a1 * a2x * a2x * b2 * btg * btg - adnh * ubry3;
    const real aubm = 54.0f * a1 * a1 * a2x * b2 * c1 * btg - adnm * ubry3;
    const real bubh = (9.0f * a1 * a2x + 3.0f * a2x * b2) * btg
                    - bdnh * ubry3;
    const real bubm = 18.0f * a1 * a1 * c1 - bdnm * ubry3;
    const real cubr = 1.0f - ubry3;
    const real rcubr = 1.0f / cubr;
    const real elcbl = 0.77f;
    real el0 = sh_min(alph * szq * 0.5f / sq, el0max);   // :1966
    el0 = sh_max(el0, el0min);
    epshol = sh_min(epshol, 0.0f);               // :1979
    real ckp = elcbl * gfk_pow(1.0f - 8.0f * epshol, 1.0f / 3.0f);   // :1980
    real fcor = sh_max(corfv, eps1);              // :2001 f = max(corf,eps1)
    real rlambda = fcor / (blckdr * ustv);      // ustar == 0 -> inf -> el == 0

    // Keep two unsmoothed ratios. At k the full stencil for k-1 is
    // available. Stable levels still contribute their raw ratios.
    real rel2 = 0.0f, rel1 = 0.0f, elm1 = 0.0f, len1 = 0.0f;
    real en1 = 0.0f, pr1 = 0.0f, bpr1 = 0.0f, qprev = 0.0f;
    real zlo = zq[1], zmid = zq[2], ahprev = 0.0f;
    real ulo = SH_UX(1), vlo = SH_VX(1), thlo = thx[1], tvlo = thvx[1];
    real qvlo = SH_QVX(1), qclo = SH_QCX(1);
    for (int k = 2; k <= kte; ++k) {
        const real zhi = zq[k + 1];
        const real span = zhi - zlo;
        const real th = thx[k], tv = thvx[k];
        const real ux = SH_UX(k), vx = SH_VX(k);
        const real vap = SH_QVX(k), cloud = SH_QCX(k);
        const real q2 = sh8_maxc(__fmul_rn(2.0f, SH_TKEX(k)), 0.0001f);
        const real akml = SH_G(exch_m, k), akhl = SH_G(exch_h, k);
        const bool active = pblflg && k <= kpbl;
        real mf = 0.0f, uf = 0.0f, vf = 0.0f, qf0 = 0.0f;
        if (active) {
            mf = mfk[k]; uf = ufxk[k]; vf = vfxk[k]; qf0 = qfxk[k];
        }

        // The original inversion search adds ct = +0 only to positive dth.
        real dth = th - thlo;
        real rdz = 2.0f / span;
        real du = ux - ulo, dv = vx - vlo;
        real s2l = (du * du + dv * dv) * rdz * rdz;   // integer **2 -> multiply
        if (active) {
            real suk = du * rdz;
            real svk = dv * rdz;
            s2l = (suk - hgamu / hpbl - uf) * suk
                + (svk - hgamv / hpbl - vf) * svk;
        }
        s2l = sh_max(s2l, epsgm);
        // In sh_mixlen both TX products also feed THX divisions. Keep
        // their individual rounding even though thx is already cached.
        real tem = __fadd_rn(SH_TX(k), SH_TX(k - 1)) * 0.5f;
        real thm = (th + thlo) * 0.5f;
        real a = thm * ep1;                      // p608 == ep1
        real b = (elocp / tem - 1.0f - ep1) * thm;
        // In the original sum dth multiplies in the FMA, not a.
        real ghl = (dth * ((vap + qvlo + cloud + qclo) * (0.5f * ep1) + 1.0f)
                    + __fmul_rn(vap - qvlo + cloud - qclo, a)
                    + (cloud - qclo) * b) * rdz;
        if (active)                 // :1918-1920
            ghl = ghl - mf - (hgamq / hpbl + qf0) * a;
        if (fabsf(ghl) <= epsgh)
            ghl = epsgh;
        real en2 = ghl * g_qnse / thm;
        real elm;
        if (ghl >= epsgh) {
            if (s2l / ghl <= requ) {
                elm = epsl;
            } else {
                real aubr = (aubm * s2l + aubh * ghl) * ghl;
                real bubr = bubm * s2l + bubh * ghl;
                real qol2st = (-0.5f * bubr
                               + sqrtf(bubr * bubr * 0.25f - aubr * cubr))
                            * rcubr;
                real eloq2x = 1.0f / qol2st;
                elm = sh_max(sqrtf(eloq2x * q2), epsl);
            }
        } else {
            real aden = (adnm * s2l + adnh * ghl) * ghl;
            real bden = bdnm * s2l + bdnh * ghl;
            real qol2un = -0.5f * bden + sqrtf(bden * bden * 0.25f - aden);
            real eloq2x = 1.0f / (qol2un + epsru);
            elm = sh_max(sqrtf(eloq2x * q2), epsl);
        }

        real len;
        if (k > kpbl) {
            len = __fmul_rn(span, elfc);
        } else {
            real vkrmz = (zmid - zq[1]) * karman;
            if (pblflg)
                vkrmz = ckp * (zmid - zq[1]) * karman;
            len = vkrmz / (vkrmz / el0 + 1.0f);
        }
        real rel = k <= kpbl ? len / elm : 0.0f;

        // prodq2 divides by deltaz, mixlen multiplies by rdz.
        real deltaz = 0.5f * span;
        real suk = du / deltaz;
        real svk = dv / deltaz;
        real gthvk = (tv - tvlo) / deltaz;
        real govrthvk = g_qnse / (0.5f * (tv + tvlo));
        real pru, prv;
        if (active) {
            pru = (akml * (suk - hgamu / hpbl - uf)) * suk;
            prv = (akml * (svk - hgamv / hpbl - vf)) * svk;
        } else {
            pru = akml * suk * suk;
            prv = akml * svk * svk;
        }
        real pr = pru + prv;
        real bpr;
        if (active) {
            bpr = (akhl * (gthvk - mf
                           - (hgamq / hpbl + qf0) * ep1 * thm))
                * govrthvk;
        } else {
            bpr = akhl * gthvk * govrthvk;
        }

        // Finish the preceding level once the right neighbor is known.
        if (k > 2) {
            if (k >= 4 && k <= kpbl) {
                real srel = sh_min(((rel2 + rel) * 0.5f + rel1) * 0.5f, rel1);
                len1 = sh_max(srel * elm1, epsl);
            }
            if (en1 >= 0.0f) {
                real vkrmz = (zlo - zq[1]) * karman;
                real rlb = rlambda + 1.0f / vkrmz;
                real rln = __fdiv_rn(sqrtf(2.0f * en1 / qprev), cn);
                len1 = 1.0f / (rlb + rln);
            }
            SH_G(el, k - 1) = len1;
            real q2l = sh8_maxc(qprev, epsq2l);
            real disel = sh8_min(dxy, ceps * len1);
            disel = sh8_maxc(disel, 0.01f);
            real dis = gfk_pow(q2l, 1.5f) / disel;
            q2l = q2l + 2.0f * (pr1 - bpr1 - dis) * dt;
            prod[k - 1] = sh8_maxc(q2l, epsq2l);
        }
        rel2 = rel1; rel1 = rel; elm1 = elm; len1 = len;
        en1 = en2; qprev = q2; pr1 = pr; bpr1 = bpr;

        real ptke = 1.0f;
        if (pblflg && k - 1 <= kpbl) {
            real zfacdx = 0.2f * hpbl / za[k - 1];
            real delxy_l = dxy * sh8_maxc(zfacdx, 1.0f);
            ptke = sh_ptke(delxy_l, hpbl);
        }
        if (active) {
            real zak0 = __fmul_rn(0.5f, zmid + zlo);
            zf[k] = gfk_pow(zak0 / hpbl, 3.0f);
        }
        dtoz[k] = (dt + dt) / span;
        real ah = akhl / span;
        if (k == 2) {
            akqs = c_k * ah;
            akqs = __fmul_rn(akqs, ptke);
        } else {
            real a0 = c_k * (ah + ahprev);
            akq[k] = __fmul_rn(a0, ptke);
        }
        ahprev = ah;
        zlo = zmid; zmid = zhi;
        ulo = ux; vlo = vx; thlo = th; tvlo = tv;
        qvlo = vap; qclo = cloud;
    }
    // kte cannot be in the smoothing interval, even when kpbl == kte.
    if (en1 >= 0.0f) {
        real vkrmz = (zlo - zq[1]) * karman;
        real rlb = rlambda + 1.0f / vkrmz;
        real rln = __fdiv_rn(sqrtf(2.0f * en1 / qprev), cn);
        len1 = 1.0f / (rlb + rln);
    }
    SH_G(el, kte) = len1;
    real q2l = sh8_maxc(qprev, epsq2l);
    real disel = sh8_min(dxy, ceps * len1);
    disel = sh8_maxc(disel, 0.01f);
    real dis = gfk_pow(q2l, 1.5f) / disel;
    q2l = q2l + 2.0f * (pr1 - bpr1 - dis) * dt;
    real topq = sh8_maxc(q2l, epsq2l);

    // Descending diffusion elimination. Carry the row above in registers.
    real an = akq[kte], dn = dtoz[kte];
    real cnxt = -__fmul_rn(dn, an);
    real mn = dn * an + 1.0f;
    real rn = topq;
    cr[kte] = cnxt;
    cm[kte] = mn;
    rsq2[kte] = rn;
    for (int k = kte - 1; k >= 3; --k) {
        real d = dtoz[k], a = akq[k];
        real cf = -(d * an / mn);
        real m = -__fmul_rn(cnxt, cf) + (an + a) * d + 1.0f;
        real r = -(rn * cf) + prod[k];
        if (pblflg && k < kpbl) {
            r = r - d * (2.0f * hgame[k] / hpbl) * an
                  * (zq[k + 1] - zq[k])
                  + d * (2.0f * hgame[k - 1] / hpbl) * a
                  * (zq[k] - zq[k - 1]);
            r = r - d * 2.0f * efxpbl * zf[k + 1]
                  + d * 2.0f * efxpbl * zf[k];
        }
        cr[k] = cnxt = -__fmul_rn(d, a);
        cm[k] = mn = m;
        rsq2[k] = rn = r;
        an = a;
    }
    real dtozs = dtoz[2];
    real cf = -(dtozs * an / mn);
    // As in sh_vdifq, round the products with cf and fuse the other
    // product in each difference.
    real q = dtozs * akqs * qsurface - __fmul_rn(rn, cf) + prod[2];
    if (pblflg && 2 < kpbl) {
        q = q - dtozs * (2.0f * hgame[2] / hpbl) * an * (zq[3] - zq[2])
          + dtozs * (2.0f * hgame[1] / hpbl) * akqs * (zq[2] - zq[1]);
        q = q - dtozs * 2.0f * efxpbl * zf[3]
              + dtozs * 2.0f * efxpbl * zf[2];
    }
    q = q / ((an + akqs) * dtozs - __fmul_rn(cnxt, cf) + 1.0f);
    // Only the published value is floored. The recurrence uses raw q.
    SH_G(tke_out, 1) = 0.5f * sh8_max(qsurface, epsq2l);
    SH_G(tke_out, 2) = 0.5f * sh8_max(q, epsq2l);
    #pragma unroll 4
    for (int k = 3; k <= kte; ++k) {
        q = (-(cr[k] * q) + rsq2[k]) / cm[k];
        SH_G(tke_out, k) = 0.5f * sh8_max(q, epsq2l);
    }

    hpbl_out[col] = hpbl;
    kpbl_out[col] = kpbl;
    wstar_out[col] = wstar;
    delta_out[col] = delta;
}

extern "C" __global__ void shinhong480_one_pass(SH8_PARAMS) {
    shinhong480_one_pass_body(SH8_ARGS);
}
