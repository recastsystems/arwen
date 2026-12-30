// WRF v4.8.1 phys/module_mp_ntu.F: the statements v4.8.1 adds to v4.8.0, by place.
// Public domain; written by tools/ntu_wrf471_oracle/blocks_481.py from f2cu.py's transcription,
// SHA256 0b3b2fd0d380677d0273965d72ef0e6bf8f1c7bbd9f74bfa70d57c0bd29540b5
// gpuwm.mp_generations puts each block into ntu.cu and ntu_parallel.cuh.  Do not edit the blocks by hand.
//@ runtime
// ln Gamma(x) for x > 0, evaluated in binary64 and rounded once.  Near 1 and 2, where it is zero, the Taylor series about
// 2 keeps the relative precision (its coefficients are (zeta(k)-1)/k, from their own sums); from 10 up it is Stirling's
// series; the recurrence Gamma(x+1) = x Gamma(x) leads there from the values between.
NTU_DEV_BIG float ntu_log_gamma(float X) {
    static const double C[34] = {0.42278433509846713, 0.3224670334241132, -0.0673523010531981, 0.020580808427784546, -0.007385551028673986, 0.0028905103307415234, -0.001192753911703261, 0.0005096695247430425, -0.00022315475845357939, 9.945751278180853e-05, -4.492623673813314e-05, 2.050721277567069e-05, -9.439488275268397e-06, 4.374866789907488e-06, -2.039215753801366e-06, 9.55141213040742e-07, -4.492469198764566e-07, 2.1207184805554665e-07, -1.0043224823968099e-07, 4.7698101693639804e-08, -2.2711094608943164e-08, 1.0838659214896955e-08, -5.183475041970047e-09, 2.4836745438024785e-09, -1.1921401405860912e-09, 5.731367241678862e-10, -2.7595228851242334e-10, 1.330476437424449e-10, -6.4229645638381e-11, 3.1044247747322276e-11, -1.5021384080754142e-11, 7.275974480239079e-12, -3.527742476575915e-12, 1.711991790559618e-12};
    double y = (double)X, back = 0.0;
    if (!(X > 0.0f)) return lgammaf(X);
    if (y < 2.5) {
        while (y < 1.5) { back += NTU_LOG(y); y += 1.0; }
        const double z = y - 2.0;
        double s = 0.0;
        for (int k = 33; k >= 0; --k) s = C[k] + z * s;
        return (float)(z * s - back);
    }
    double p = 1.0;
    while (y < 10.0) { p *= y; y += 1.0; }
    const double r = 1.0 / y, q = r * r;
    const double tail = r * (1.0 / 12.0 - q * (1.0 / 360.0 - q * (1.0 / 1260.0 - q * (1.0 / 1680.0
                        - q * (1.0 / 1188.0 - q * (691.0 / 360360.0 - q * (1.0 / 156.0)))))));
    return (float)((((y - 0.5) * NTU_LOG(y) - y) + 0.91893853320467274178) + (tail - (p > 1.0 ? NTU_LOG(p) : 0.0)));
}
#define NTU_LGAMMAF(x) ntu_log_gamma(x)
#define NTU_ATANF(x)  ((float)atan((double)(x)))
//@ params
#define NTU_MLRA ntu_bits_f(0x3E99999Au) /* 0.3 */
#define NTU_DBZWL ntu_bits_f(0x3DE147AEu) /* 0.11 */
#define NTU_ZXMIN ntu_bits_f(0x10FD87B6u) /* 1.E-28 */
//@ arrays
    float SMLF[NTU_KMAX] = {};
    float GMLF[NTU_KMAX] = {};
    float HMLF[NTU_KMAX] = {};
    float ZZHR[NTU_KMAX] = {};
    float ZZHI[NTU_KMAX] = {};
    float ZZHS[NTU_KMAX] = {};
    float ZZHG[NTU_KMAX] = {};
    float ZZHH[NTU_KMAX] = {};
    float EPSIN[NTU_KMAX] = {};
    float EPSS[NTU_KMAX] = {};
    float ALPHE[NTU_KMAX] = {};
    float LAMDZ[NTU_KMAX] = {};
    float NEREL[NTU_KMAX] = {};
    float SCAWA[NTU_KMAX] = {};
    float SCAWB[NTU_KMAX] = {};
    float SCAW0[NTU_KMAX] = {};
    float SCAKW[NTU_KMAX] = {};
    float SCAW1[NTU_KMAX] = {};
    float ORA0[NTU_KMAX] = {};
    float LLMR[NTU_KMAX] = {};
    float LAR2[NTU_KMAX] = {};
    float LMDR[NTU_KMAX] = {};
    float EORA[NTU_KMAX] = {};
    float ORZHR[NTU_KMAX] = {};
    float FDBZR[NTU_KMAX] = {};
    float LLMI[NTU_KMAX] = {};
    float LAI2[NTU_KMAX] = {};
    float LROI[NTU_KMAX] = {};
    float LMDI[NTU_KMAX] = {};
    float LAI22[NTU_KMAX] = {};
    float LAI23[NTU_KMAX] = {};
    float LMDI2[NTU_KMAX] = {};
    float LMDI3[NTU_KMAX] = {};
    float ZETA2[NTU_KMAX] = {};
    float ZETA3[NTU_KMAX] = {};
    float FDBZI[NTU_KMAX] = {};
    float ZHROX[NTU_KMAX] = {};
    float ORZHI[NTU_KMAX] = {};
    float ZHZET[NTU_KMAX] = {};
    float MVRS[NTU_KMAX] = {};
    float LAMSMIN[NTU_KMAX] = {};
    float LAMSMAX[NTU_KMAX] = {};
    float SMLV[NTU_KMAX] = {};
    float DSMM[NTU_KMAX] = {};
    float ORAR[NTU_KMAX] = {};
    float ORA1[NTU_KMAX] = {};
    float ORA2[NTU_KMAX] = {};
    float ORA3[NTU_KMAX] = {};
    float LLMS[NTU_KMAX] = {};
    float LAS2[NTU_KMAX] = {};
    float LROS[NTU_KMAX] = {};
    float FDBZS[NTU_KMAX] = {};
    float SCA0[NTU_KMAX] = {};
    float SCALA[NTU_KMAX] = {};
    float SCALB[NTU_KMAX] = {};
    float SCAFA[NTU_KMAX] = {};
    float SCAFB[NTU_KMAX] = {};
    float RADS[NTU_KMAX] = {};
    float MVRG[NTU_KMAX] = {};
    float GASPR[NTU_KMAX] = {};
    float LAMGMIN[NTU_KMAX] = {};
    float LAMGMAX[NTU_KMAX] = {};
    float LLMG[NTU_KMAX] = {};
    float LAG2[NTU_KMAX] = {};
    float LROG[NTU_KMAX] = {};
    float FDBZG[NTU_KMAX] = {};
    float GMLV[NTU_KMAX] = {};
    float DGMM[NTU_KMAX] = {};
    float RADG[NTU_KMAX] = {};
    float HMLV[NTU_KMAX] = {};
    float RADH[NTU_KMAX] = {};
    float LLMH[NTU_KMAX] = {};
    float LAH2[NTU_KMAX] = {};
    float FDBZH[NTU_KMAX] = {};
//@ mixture
    const float MIXA = (-1.0892332E-2f);
    const float MIXB = 2.0820143E-2f;
    const float MIXC = 4.8553456E-6f;
    const float MIXD = (-7.6529057E-5f);
    const float MIXE = (-1.1783334E-9f);
    const float MIXF = (-2.9599665E-6f);
//@ clear
        if (true) {
            if ((DIAGFLAG && (DO_RADAR_REF == 1))) {
                DBZM3D[(K) - (KTS)] = (-60.0f);
                RADS[(K) - (KTS)] = 0.0f;
                RADG[(K) - (KTS)] = 0.0f;
                RADH[(K) - (KTS)] = 0.0f;
                ZZHR[(K) - (KTS)] = NTU_ZXMIN;
                ZZHI[(K) - (KTS)] = NTU_ZXMIN;
                ZZHS[(K) - (KTS)] = NTU_ZXMIN;
                ZZHG[(K) - (KTS)] = NTU_ZXMIN;
                ZZHH[(K) - (KTS)] = NTU_ZXMIN;
                TC3D[(K) - (KTS)] = (TK3D[(K) - (KTS)] - NTU_TK0C);
                EPSIN[(K) - (KTS)] = ((5.27137f + (2.16474E-2f * TC3D[(K) - (KTS)])) - (1.31198E-3f * ntu_sq(TC3D[(K) - (KTS)])));
                EPSS[(K) - (KTS)] = (78.54f * (((1.0f - (4.579E-3f * (TC3D[(K) - (KTS)] - 25.0f))) + (1.19E-5f * ntu_sq((TC3D[(K) - (KTS)] - 25.0f)))) - (2.8E-8f * NTU_POWF((TC3D[(K) - (KTS)] - 25.0f), 3.0f))));
                ALPHE[(K) - (KTS)] = ((-(16.8129f / TK3D[(K) - (KTS)])) + 6.09265E-2f);
                LAMDZ[(K) - (KTS)] = ((3.3836E-4f * NTU_EXPF((2513.98f / TK3D[(K) - (KTS)]))) * 1.0E-2f);
                NEREL[(K) - (KTS)] = ((1.0f + ((2.0f * NTU_POWF((LAMDZ[(K) - (KTS)] / NTU_DBZWL), (1.0f - ALPHE[(K) - (KTS)]))) * NTU_SINF(((NTU_PI * ALPHE[(K) - (KTS)]) / 2.0f)))) + NTU_POWF((LAMDZ[(K) - (KTS)] / NTU_DBZWL), (2.0f - (2.0f * ALPHE[(K) - (KTS)]))));
                SCAWA[(K) - (KTS)] = (EPSIN[(K) - (KTS)] + (((EPSS[(K) - (KTS)] - EPSIN[(K) - (KTS)]) * ((NTU_POWF((LAMDZ[(K) - (KTS)] / NTU_DBZWL), (1.0f - ALPHE[(K) - (KTS)])) * NTU_SINF(((ALPHE[(K) - (KTS)] * NTU_PI) / 2.0f))) + 1.0f)) / NEREL[(K) - (KTS)]));
                SCAWB[(K) - (KTS)] = ((((EPSS[(K) - (KTS)] - EPSIN[(K) - (KTS)]) * (NTU_POWF((LAMDZ[(K) - (KTS)] / NTU_DBZWL), (1.0f - ALPHE[(K) - (KTS)])) * NTU_COSF(((ALPHE[(K) - (KTS)] * NTU_PI) / 2.0f)))) / NEREL[(K) - (KTS)]) + ((1.25664f * NTU_DBZWL) / 1.88496f));
                SCAW0[(K) - (KTS)] = (((ntu_sq(SCAWA[(K) - (KTS)]) + (4.0f * SCAWA[(K) - (KTS)])) + 4.0f) + ntu_sq(SCAWB[(K) - (KTS)]));
                SCAKW[(K) - (KTS)] = (ntu_sq(((((ntu_sq(SCAWA[(K) - (KTS)]) + SCAWA[(K) - (KTS)]) - 2.0f) + ntu_sq(SCAWB[(K) - (KTS)])) / SCAW0[(K) - (KTS)])) + ntu_sq(((3.0f * SCAWB[(K) - (KTS)]) / SCAW0[(K) - (KTS)])));
                SCAW1[(K) - (KTS)] = sqrtf((ntu_sq(((SCAWA[(K) - (KTS)] - 1.0f) / (ntu_sq((SCAWA[(K) - (KTS)] - 1.0f)) + ntu_sq(SCAWB[(K) - (KTS)])))) + (SCAWB[(K) - (KTS)] / ntu_sq((ntu_sq((SCAWA[(K) - (KTS)] - 1.0f)) + ntu_sq(SCAWB[(K) - (KTS)]))))));
            }
        }
//@ rain
            if (true) {
                if ((DIAGFLAG && (DO_RADAR_REF == 1))) {
                    ORA0[(K) - (KTS)] = 10.0f;
                    LLMR[(K) - (KTS)] = NTU_LOGF(LAMR[(K) - (KTS)]);
                    LAR2[(K) - (KTS)] = NTU_LOGF((AFAR[(K) - (KTS)] + 2.0f));
                    LMDR[(K) - (KTS)] = NTU_LOGF((1.0E6f * MVDR[(K) - (KTS)]));
                    EORA[(K) - (KTS)] = NTU_EXPF(((ORA0[(K) - (KTS)] * NTU_PI) / 180.0f));
                    ORZHR[(K) - (KTS)] = (((((((((0.90655197f - (0.22828439f * LMDR[(K) - (KTS)])) + (0.72204255f * EORA[(K) - (KTS)])) + (0.038145645f * ntu_sq(LMDR[(K) - (KTS)]))) - (0.55980115f * ntu_sq(EORA[(K) - (KTS)]))) + ((0.10191288f * LMDR[(K) - (KTS)]) * EORA[(K) - (KTS)])) - (1.1570334E-3f * NTU_POWF(LMDR[(K) - (KTS)], 3.0f))) + (0.1019446f * NTU_POWF(EORA[(K) - (KTS)], 3.0f))) + ((0.010382487f * LMDR[(K) - (KTS)]) * ntu_sq(EORA[(K) - (KTS)]))) - ((0.01654166f * ntu_sq(LMDR[(K) - (KTS)])) * EORA[(K) - (KTS)]));
                    FDBZR[(K) - (KTS)] = ((((1950.2082f + (29.685692f * LAR2[(K) - (KTS)])) - (17.761215f * sqrtf(LAR2[(K) - (KTS)]))) + (328.61414f * ntu_sq(NTU_LOGF(LLMR[(K) - (KTS)])))) - (1122.8963f * sqrtf(LLMR[(K) - (KTS)])));
                    ZZHR[(K) - (KTS)] = ((NR3D[(K) - (KTS)] * NTU_POWF(10.0f, (((FDBZR[(K) - (KTS)] - 200.0f) / 10.0f) - 18.0f))) * ORZHR[(K) - (KTS)]);
                }
            }
//@ ice
            EFRI3D[(K) - (KTS)] = ((AFAI[(K) - (KTS)] + 3.0f) / LAMI[(K) - (KTS)]);
            if (true) {
                if ((DIAGFLAG && (DO_RADAR_REF == 1))) {
                    LLMI[(K) - (KTS)] = NTU_LOGF(LAMI[(K) - (KTS)]);
                    LAI2[(K) - (KTS)] = NTU_LOGF((AFAI[(K) - (KTS)] + 2.0f));
                    LROI[(K) - (KTS)] = NTU_LOGF(RHOI[(K) - (KTS)]);
                    LMDI[(K) - (KTS)] = NTU_LOGF((1.0E6f * MVDI[(K) - (KTS)]));
                    LAI22[(K) - (KTS)] = (LAI2[(K) - (KTS)] * LAI2[(K) - (KTS)]);
                    LAI23[(K) - (KTS)] = (LAI22[(K) - (KTS)] * LAI2[(K) - (KTS)]);
                    LMDI2[(K) - (KTS)] = (LMDI[(K) - (KTS)] * LMDI[(K) - (KTS)]);
                    LMDI3[(K) - (KTS)] = (LMDI2[(K) - (KTS)] * LMDI[(K) - (KTS)]);
                    ZETA2[(K) - (KTS)] = (ZETA[(K) - (KTS)] * ZETA[(K) - (KTS)]);
                    ZETA3[(K) - (KTS)] = (ZETA2[(K) - (KTS)] * ZETA[(K) - (KTS)]);
                    if (((ADAGR[(K) - (KTS)] - 1.0f) >= NTU_SLIMIT)) {
                        ORA0[(K) - (KTS)] = 30.0f;
                        FDBZI[(K) - (KTS)] = ((((389.04082f + (18.161704f * LAI2[(K) - (KTS)])) + (1.3401764f * LAI22[(K) - (KTS)])) - (0.07360894f * LAI23[(K) - (KTS)])) - (26.137103f * LLMI[(K) - (KTS)]));
                        ZHROX[(K) - (KTS)] = (1.9382E-6f * NTU_EXPF((1.9260732373f * LROI[(K) - (KTS)])));
                        LMDI[(K) - (KTS)] = NTU_LOGF((1.0E6f * MVDI[(K) - (KTS)]));
                        EORA[(K) - (KTS)] = NTU_EXPF(((ORA0[(K) - (KTS)] * NTU_PI) / 180.0f));
                        ORZHI[(K) - (KTS)] = (((((((((1.0455067f - (0.078843114f * LMDI[(K) - (KTS)])) + (0.010633945f * EORA[(K) - (KTS)])) + (4.5711471E-5f * LMDI2[(K) - (KTS)])) - (0.03498671f * ntu_sq(EORA[(K) - (KTS)]))) + ((0.059252519f * LMDI[(K) - (KTS)]) * EORA[(K) - (KTS)])) - (1.6814661E-6f * LMDI3[(K) - (KTS)])) + (0.0078095037f * NTU_POWF(EORA[(K) - (KTS)], 3.0f))) - ((0.0076692047f * LMDI[(K) - (KTS)]) * ntu_sq(EORA[(K) - (KTS)]))) + ((2.020532E-5f * LMDI2[(K) - (KTS)]) * EORA[(K) - (KTS)]));
                        ZHZET[(K) - (KTS)] = 1.0f;
                        ZZHI[(K) - (KTS)] = ((((NI3D[(K) - (KTS)] * NTU_POWF(10.0f, (((FDBZI[(K) - (KTS)] - 200.0f) / 10.0f) - 18.0f))) * ZHROX[(K) - (KTS)]) * ZHZET[(K) - (KTS)]) * ORZHI[(K) - (KTS)]);
                    } else if (((1.0f - ADAGR[(K) - (KTS)]) >= NTU_SLIMIT)) {
                        ORA0[(K) - (KTS)] = 10.0f;
                        FDBZI[(K) - (KTS)] = ((((390.47265f + (18.157805f * LAI2[(K) - (KTS)])) + (1.3558212f * LAI22[(K) - (KTS)])) - (0.074452587f * LAI23[(K) - (KTS)])) - (26.228751f * LLMI[(K) - (KTS)]));
                        ZHROX[(K) - (KTS)] = (1.4172E-6f * NTU_EXPF((1.9687416987f * LROI[(K) - (KTS)])));
                        LMDI[(K) - (KTS)] = NTU_LOGF((1.0E6f * MVDI[(K) - (KTS)]));
                        EORA[(K) - (KTS)] = NTU_EXPF(((ORA0[(K) - (KTS)] * NTU_PI) / 180.0f));
                        ORZHI[(K) - (KTS)] = (((((((((0.67789527f - (9.5992589E-5f * LMDI[(K) - (KTS)])) + (0.7382078f * EORA[(K) - (KTS)])) - (0.0010254973f * LMDI2[(K) - (KTS)])) - (0.57079919f * ntu_sq(EORA[(K) - (KTS)]))) + ((0.025474344f * LMDI[(K) - (KTS)]) * EORA[(K) - (KTS)])) + (5.146872E-7f * LMDI3[(K) - (KTS)])) + (0.15025366f * NTU_POWF(EORA[(K) - (KTS)], 3.0f))) - ((0.021740747f * LMDI[(K) - (KTS)]) * ntu_sq(EORA[(K) - (KTS)]))) + ((9.0541117E-4f * LMDI2[(K) - (KTS)]) * EORA[(K) - (KTS)]));
                        ZHZET[(K) - (KTS)] = (((((((((1.1531946f - (0.10474946f * LMDI[(K) - (KTS)])) + (1.3268439f * ZETA[(K) - (KTS)])) + (0.013483871f * LMDI2[(K) - (KTS)])) + (3.0239757f * ZETA2[(K) - (KTS)])) - ((0.53774565f * LMDI[(K) - (KTS)]) * ZETA[(K) - (KTS)])) - (7.6839476E-4f * LMDI3[(K) - (KTS)])) + (4.3808336f * ZETA3[(K) - (KTS)])) + ((0.080046674f * LMDI[(K) - (KTS)]) * ZETA2[(K) - (KTS)])) + ((0.015810946f * LMDI2[(K) - (KTS)]) * ZETA[(K) - (KTS)]));
                        ZZHI[(K) - (KTS)] = ((((NI3D[(K) - (KTS)] * NTU_POWF(10.0f, (((FDBZI[(K) - (KTS)] - 200.0f) / 10.0f) - 18.0f))) * ZHROX[(K) - (KTS)]) * ZHZET[(K) - (KTS)]) * ORZHI[(K) - (KTS)]);
                    } else if ((fabsf((ADAGR[(K) - (KTS)] - 1.0f)) < NTU_SLIMIT)) {
                        ORA0[(K) - (KTS)] = 45.0f;
                        FDBZI[(K) - (KTS)] = ((((390.47265f + (18.157805f * LAI2[(K) - (KTS)])) + (1.3558212f * LAI22[(K) - (KTS)])) - (0.074452587f * LAI23[(K) - (KTS)])) - (26.228751f * LLMI[(K) - (KTS)]));
                        ZHROX[(K) - (KTS)] = (1.9382E-6f * NTU_EXPF((1.9260732373f * LROI[(K) - (KTS)])));
                        ORZHI[(K) - (KTS)] = 1.0f;
                        ZHZET[(K) - (KTS)] = 1.0f;
                        ZZHI[(K) - (KTS)] = ((((NI3D[(K) - (KTS)] * NTU_POWF(10.0f, (((FDBZI[(K) - (KTS)] - 200.0f) / 10.0f) - 18.0f))) * ZHROX[(K) - (KTS)]) * ZHZET[(K) - (KTS)]) * ORZHI[(K) - (KTS)]);
                    }
                }
            }
//@ snow
            EFRS3D[(K) - (KTS)] = ((AFAS[(K) - (KTS)] + 3.0f) / LAMS[(K) - (KTS)]);
            if (true) {
                if ((DIAGFLAG && (DO_RADAR_REF == 1))) {
                    if ((SMLF[(K) - (KTS)] >= NTU_MLIMIT)) {
                        S3M3D[(K) - (KTS)] = ((QS3D[(K) - (KTS)] * NTU_V2M3) / RHOS[(K) - (KTS)]);
                        MVRS[(K) - (KTS)] = ntu_fmin((NTU_DSMAX / 2.0f), ntu_fmax((NTU_DSMIN / 2.0f), NTU_POWF((((QS3D[(K) - (KTS)] / NS3D[(K) - (KTS)]) / RHOS[(K) - (KTS)]) / NTU_C4PI3), NTU_THRD)));
                        AFAS[(K) - (KTS)] = ntu_fmin(NTU_AFAMAX, ntu_fmax(NTU_AFAMIN, NTU_EXPF((((-18.420681f) - (0.5f * NTU_LOGF(NS3D[(K) - (KTS)]))) - (2.94f * NTU_LOGF(MVRS[(K) - (KTS)]))))));
                        LAMS[(K) - (KTS)] = NTU_POWF(((NTU_EXPF((NTU_LGAMMAF((AFAS[(K) - (KTS)] + 4.0f)) - NTU_LGAMMAF((AFAS[(K) - (KTS)] + 1.0f)))) * NS3D[(K) - (KTS)]) / S3M3D[(K) - (KTS)]), NTU_THRD);
                        LAMSMIN[(K) - (KTS)] = (NTU_POWF(NTU_EXPF((NTU_LGAMMAF((AFAS[(K) - (KTS)] + 4.0f)) - NTU_LGAMMAF((AFAS[(K) - (KTS)] + 1.0f)))), NTU_THRD) / NTU_DSMAX);
                        LAMSMAX[(K) - (KTS)] = (NTU_POWF(NTU_EXPF((NTU_LGAMMAF((AFAS[(K) - (KTS)] + 4.0f)) - NTU_LGAMMAF((AFAS[(K) - (KTS)] + 1.0f)))), NTU_THRD) / NTU_DSMIN);
                        if ((LAMS[(K) - (KTS)] < LAMSMIN[(K) - (KTS)])) {
                            LAMS[(K) - (KTS)] = LAMSMIN[(K) - (KTS)];
                            NS3D[(K) - (KTS)] = (S3M3D[(K) - (KTS)] * NTU_EXPF(((NTU_LGAMMAF((AFAS[(K) - (KTS)] + 1.0f)) - NTU_LGAMMAF((AFAS[(K) - (KTS)] + 4.0f))) + (3.0f * NTU_LOGF(LAMS[(K) - (KTS)])))));
                        } else if ((LAMS[(K) - (KTS)] > LAMSMAX[(K) - (KTS)])) {
                            LAMS[(K) - (KTS)] = LAMSMAX[(K) - (KTS)];
                            NS3D[(K) - (KTS)] = (S3M3D[(K) - (KTS)] * NTU_EXPF(((NTU_LGAMMAF((AFAS[(K) - (KTS)] + 1.0f)) - NTU_LGAMMAF((AFAS[(K) - (KTS)] + 4.0f))) + (3.0f * NTU_LOGF(LAMS[(K) - (KTS)])))));
                        }
                        SMLV[(K) - (KTS)] = NTU_POWF((RHOS[(K) - (KTS)] / (((NTU_RHOW / SMLF[(K) - (KTS)]) - NTU_RHOW) + RHOS[(K) - (KTS)])), NTU_MLRA);
                        DSMM[(K) - (KTS)] = (MVDS[(K) - (KTS)] * 1.0E3f);
                        SASPR[(K) - (KTS)] = ((SMLF[(K) - (KTS)] * ntu_fmax(0.4f, ((((0.9951f + (2.51E-2f * DSMM[(K) - (KTS)])) - (3.644E-2f * ntu_sq(DSMM[(K) - (KTS)]))) + (5.303E-3f * NTU_POWF(DSMM[(K) - (KTS)], 3.0f))) - (2.492E-4f * NTU_POWF(DSMM[(K) - (KTS)], 4.0f))))) + ((1.0f - SMLF[(K) - (KTS)]) * SASPR[(K) - (KTS)]));
                        RHOS[(K) - (KTS)] = ntu_fmin(NTU_RHOIMAX, ntu_fmax(NTU_RHOIMIN, ((SMLF[(K) - (KTS)] * NTU_RHOW) + ((1.0f - SMLF[(K) - (KTS)]) * RHOS[(K) - (KTS)]))));
                        ORA0[(K) - (KTS)] = ((10.0f * SMLF[(K) - (KTS)]) + ((1.0f - SMLF[(K) - (KTS)]) * 40.0f));
                        ORAR[(K) - (KTS)] = NTU_EXPF((-(2.0f * ntu_sq(((ORA0[(K) - (KTS)] * NTU_PI) / 1.8E2f)))));
                        ORA1[(K) - (KTS)] = (((3.0f + (4.0f * ORAR[(K) - (KTS)])) + NTU_POWF(ORAR[(K) - (KTS)], 4.0f)) / 8.0f);
                        ORA2[(K) - (KTS)] = (((3.0f - (4.0f * ORAR[(K) - (KTS)])) + NTU_POWF(ORAR[(K) - (KTS)], 4.0f)) / 8.0f);
                        ORA3[(K) - (KTS)] = ((1.0f - NTU_POWF(ORAR[(K) - (KTS)], 4.0f)) / 8.0f);
                        SCA0[(K) - (KTS)] = ntu_fmax(1.0E-6f, sqrtf((NTU_POWF(SASPR[(K) - (KTS)], (-2.0f)) - 1.0f)));
                        SCALA[(K) - (KTS)] = (((1.0f + ntu_sq(SCA0[(K) - (KTS)])) / ntu_sq(SCA0[(K) - (KTS)])) * (1.0f - (NTU_ATANF(SCA0[(K) - (KTS)]) / SCA0[(K) - (KTS)])));
                        SCALB[(K) - (KTS)] = ((1.0f - SCALA[(K) - (KTS)]) / 2.0f);
                        SCAW1[(K) - (KTS)] = (((((MIXA + (MIXB / SMLV[(K) - (KTS)])) + (MIXC * RHOS[(K) - (KTS)])) + (MIXD / ntu_sq(SMLV[(K) - (KTS)]))) + (MIXE * ntu_sq(RHOS[(K) - (KTS)]))) + ((MIXF * RHOS[(K) - (KTS)]) / SMLV[(K) - (KTS)]));
                        SCAFA[(K) - (KTS)] = (1.0f / (SCALA[(K) - (KTS)] + SCAW1[(K) - (KTS)]));
                        SCAFB[(K) - (KTS)] = (1.0f / (SCALB[(K) - (KTS)] + SCAW1[(K) - (KTS)]));
                        RADS[(K) - (KTS)] = (NS3D[(K) - (KTS)] * NTU_EXPF(((NTU_LGAMMAF((AFAS[(K) - (KTS)] + 7.0f)) - NTU_LGAMMAF((AFAS[(K) - (KTS)] + 1.0f))) - (6.0f * NTU_LOGF(LAMS[(K) - (KTS)])))));
                        ZZHS[(K) - (KTS)] = ntu_fmax(NTU_ZXMIN, ((RADS[(K) - (KTS)] * (((ORA1[(K) - (KTS)] * ntu_sq(SCAFB[(K) - (KTS)])) + (((2.0f * ORA3[(K) - (KTS)]) * SCAFA[(K) - (KTS)]) * SCAFB[(K) - (KTS)])) + (ORA2[(K) - (KTS)] * ntu_sq(SCAFA[(K) - (KTS)])))) / (9.0f * SCAKW[(K) - (KTS)])));
                    } else {
                        ORA0[(K) - (KTS)] = 40.0f;
                        ORAR[(K) - (KTS)] = NTU_EXPF((-(2.0f * ntu_sq(((ORA0[(K) - (KTS)] * NTU_PI) / 1.8E2f)))));
                        LLMS[(K) - (KTS)] = NTU_LOGF(LAMS[(K) - (KTS)]);
                        LAS2[(K) - (KTS)] = NTU_LOGF((AFAS[(K) - (KTS)] + 2.0f));
                        LROS[(K) - (KTS)] = NTU_LOGF(RHOS[(K) - (KTS)]);
                        FDBZS[(K) - (KTS)] = ((((428.62235f + (18.226687f * LAS2[(K) - (KTS)])) + (1.299724f * ntu_sq(LAS2[(K) - (KTS)]))) - (0.070558679f * NTU_POWF(LAS2[(K) - (KTS)], 3.0f))) - (26.070123f * LLMS[(K) - (KTS)]));
                        ZHROX[(K) - (KTS)] = (1.544E-5f * NTU_EXPF((1.95714566f * LROS[(K) - (KTS)])));
                        ZZHS[(K) - (KTS)] = ((NS3D[(K) - (KTS)] * NTU_POWF(10.0f, (((FDBZS[(K) - (KTS)] - 250.0f) / 10.0f) - 18.0f))) * ZHROX[(K) - (KTS)]);
                    }
                }
            }
//@ graupel
            if (true) {
                if ((DIAGFLAG && (DO_RADAR_REF == 1))) {
                    if ((GMLF[(K) - (KTS)] >= NTU_MLIMIT)) {
                        G3M3D[(K) - (KTS)] = ((QG3D[(K) - (KTS)] * NTU_V2M3) / RHOG[(K) - (KTS)]);
                        MVRG[(K) - (KTS)] = ntu_fmin((NTU_DGMAX / 2.0f), ntu_fmax((NTU_DGMIN / 2.0f), NTU_POWF((((QG3D[(K) - (KTS)] / NG3D[(K) - (KTS)]) / RHOG[(K) - (KTS)]) / NTU_C4PI3), NTU_THRD)));
                        AFAG[(K) - (KTS)] = ntu_fmin(NTU_AFAMAX, ntu_fmax(NTU_AFAMIN, NTU_EXPF((((-18.420681f) - (0.5f * NTU_LOGF(NG3D[(K) - (KTS)]))) - (2.94f * NTU_LOGF(MVRG[(K) - (KTS)]))))));
                        LAMG[(K) - (KTS)] = NTU_POWF(((NTU_EXPF((NTU_LGAMMAF((AFAG[(K) - (KTS)] + 4.0f)) - NTU_LGAMMAF((AFAG[(K) - (KTS)] + 1.0f)))) * NG3D[(K) - (KTS)]) / G3M3D[(K) - (KTS)]), NTU_THRD);
                        LAMGMIN[(K) - (KTS)] = (NTU_POWF(NTU_EXPF((NTU_LGAMMAF((AFAG[(K) - (KTS)] + 4.0f)) - NTU_LGAMMAF((AFAG[(K) - (KTS)] + 1.0f)))), NTU_THRD) / NTU_DGMAX);
                        LAMGMAX[(K) - (KTS)] = (NTU_POWF(NTU_EXPF((NTU_LGAMMAF((AFAG[(K) - (KTS)] + 4.0f)) - NTU_LGAMMAF((AFAG[(K) - (KTS)] + 1.0f)))), NTU_THRD) / NTU_DGMIN);
                        if ((LAMG[(K) - (KTS)] < LAMGMIN[(K) - (KTS)])) {
                            LAMG[(K) - (KTS)] = LAMGMIN[(K) - (KTS)];
                            NG3D[(K) - (KTS)] = (G3M3D[(K) - (KTS)] * NTU_EXPF(((NTU_LGAMMAF((AFAG[(K) - (KTS)] + 1.0f)) - NTU_LGAMMAF((AFAG[(K) - (KTS)] + 4.0f))) + (3.0f * NTU_LOGF(LAMG[(K) - (KTS)])))));
                        } else if ((LAMG[(K) - (KTS)] > LAMGMAX[(K) - (KTS)])) {
                            LAMG[(K) - (KTS)] = LAMGMAX[(K) - (KTS)];
                            NG3D[(K) - (KTS)] = (G3M3D[(K) - (KTS)] * NTU_EXPF(((NTU_LGAMMAF((AFAG[(K) - (KTS)] + 1.0f)) - NTU_LGAMMAF((AFAG[(K) - (KTS)] + 4.0f))) + (3.0f * NTU_LOGF(LAMG[(K) - (KTS)])))));
                        }
                        GMLV[(K) - (KTS)] = NTU_POWF((RHOG[(K) - (KTS)] / (((NTU_RHOW / GMLF[(K) - (KTS)]) - NTU_RHOW) + RHOG[(K) - (KTS)])), NTU_MLRA);
                        DGMM[(K) - (KTS)] = (MVDG[(K) - (KTS)] * 1.0E3f);
                        GASPR[(K) - (KTS)] = ((GMLF[(K) - (KTS)] * ntu_fmax(0.4f, ((((0.9951f + (2.51E-2f * DGMM[(K) - (KTS)])) - (3.644E-2f * ntu_sq(DGMM[(K) - (KTS)]))) + (5.303E-3f * NTU_POWF(DGMM[(K) - (KTS)], 3.0f))) - (2.492E-4f * NTU_POWF(DGMM[(K) - (KTS)], 4.0f))))) + (1.0f - GMLF[(K) - (KTS)]));
                        RHOG[(K) - (KTS)] = ntu_fmin(900.0f, ntu_fmax(100.0f, ((GMLF[(K) - (KTS)] * NTU_RHOW) + ((1.0f - GMLF[(K) - (KTS)]) * RHOG[(K) - (KTS)]))));
                        ORA0[(K) - (KTS)] = ((10.0f * GMLF[(K) - (KTS)]) + ((1.0f - GMLF[(K) - (KTS)]) * 40.0f));
                        ORAR[(K) - (KTS)] = NTU_EXPF((-(2.0f * ntu_sq(((ORA0[(K) - (KTS)] * NTU_PI) / 1.8E2f)))));
                        ORA1[(K) - (KTS)] = (((3.0f + (4.0f * ORAR[(K) - (KTS)])) + NTU_POWF(ORAR[(K) - (KTS)], 4.0f)) / 8.0f);
                        ORA2[(K) - (KTS)] = (((3.0f - (4.0f * ORAR[(K) - (KTS)])) + NTU_POWF(ORAR[(K) - (KTS)], 4.0f)) / 8.0f);
                        ORA3[(K) - (KTS)] = ((1.0f - NTU_POWF(ORAR[(K) - (KTS)], 4.0f)) / 8.0f);
                        if ((GASPR[(K) - (KTS)] < 0.99f)) {
                            SCA0[(K) - (KTS)] = ntu_fmax(1.0E-6f, sqrtf((NTU_POWF(GASPR[(K) - (KTS)], (-2.0f)) - 1.0f)));
                            SCALA[(K) - (KTS)] = (((1.0f + ntu_sq(SCA0[(K) - (KTS)])) / ntu_sq(SCA0[(K) - (KTS)])) * (1.0f - (NTU_ATANF(SCA0[(K) - (KTS)]) / SCA0[(K) - (KTS)])));
                        } else {
                            SCALA[(K) - (KTS)] = NTU_THRD;
                        }
                        SCALB[(K) - (KTS)] = ((1.0f - SCALA[(K) - (KTS)]) / 2.0f);
                        SCAW1[(K) - (KTS)] = (((((MIXA + (MIXB / GMLV[(K) - (KTS)])) + (MIXC * RHOG[(K) - (KTS)])) + (MIXD / ntu_sq(GMLV[(K) - (KTS)]))) + (MIXE * ntu_sq(RHOG[(K) - (KTS)]))) + ((MIXF * RHOG[(K) - (KTS)]) / GMLV[(K) - (KTS)]));
                        SCAFA[(K) - (KTS)] = (1.0f / (SCALA[(K) - (KTS)] + SCAW1[(K) - (KTS)]));
                        SCAFB[(K) - (KTS)] = (1.0f / (SCALB[(K) - (KTS)] + SCAW1[(K) - (KTS)]));
                        RADG[(K) - (KTS)] = (NG3D[(K) - (KTS)] * NTU_EXPF(((NTU_LGAMMAF((AFAG[(K) - (KTS)] + 7.0f)) - NTU_LGAMMAF((AFAG[(K) - (KTS)] + 1.0f))) - (6.0f * NTU_LOGF(LAMG[(K) - (KTS)])))));
                        ZZHG[(K) - (KTS)] = ntu_fmax(NTU_ZXMIN, ((RADG[(K) - (KTS)] * (((ORA1[(K) - (KTS)] * ntu_sq(SCAFB[(K) - (KTS)])) + (((2.0f * ORA3[(K) - (KTS)]) * SCAFA[(K) - (KTS)]) * SCAFB[(K) - (KTS)])) + (ORA2[(K) - (KTS)] * ntu_sq(SCAFA[(K) - (KTS)])))) / (9.0f * SCAKW[(K) - (KTS)])));
                        ZZHG[(K) - (KTS)] = (ZZHG[(K) - (KTS)] * ((ntu_fmax(0.0f, ((-(0.1f * AFAG[(K) - (KTS)])) + 0.5f)) * GMLF[(K) - (KTS)]) + 1.0f));
                    } else {
                        ORA0[(K) - (KTS)] = 40.0f;
                        ORAR[(K) - (KTS)] = NTU_EXPF((-(2.0f * ntu_sq(((ORA0[(K) - (KTS)] * NTU_PI) / 1.8E2f)))));
                        LLMG[(K) - (KTS)] = NTU_LOGF(LAMG[(K) - (KTS)]);
                        LAG2[(K) - (KTS)] = NTU_LOGF((AFAG[(K) - (KTS)] + 2.0f));
                        LROG[(K) - (KTS)] = NTU_LOGF(RHOG[(K) - (KTS)]);
                        ZHROX[(K) - (KTS)] = (1.544E-5f * NTU_EXPF((1.95714566f * LROG[(K) - (KTS)])));
                        FDBZG[(K) - (KTS)] = ((((428.62235f + (18.226687f * LAG2[(K) - (KTS)])) + (1.299724f * ntu_sq(LAG2[(K) - (KTS)]))) - (0.070558679f * NTU_POWF(LAG2[(K) - (KTS)], 3.0f))) - (26.070123f * LLMG[(K) - (KTS)]));
                        ZZHG[(K) - (KTS)] = ((NG3D[(K) - (KTS)] * NTU_POWF(10.0f, (((FDBZG[(K) - (KTS)] - 250.0f) / 10.0f) - 18.0f))) * ZHROX[(K) - (KTS)]);
                    }
                }
            }
//@ hail
            if (true) {
                if ((DIAGFLAG && (DO_RADAR_REF == 1))) {
                    if ((HMLF[(K) - (KTS)] >= NTU_MLIMIT)) {
                        ORA0[(K) - (KTS)] = ((10.0f * HMLF[(K) - (KTS)]) + ((1.0f - HMLF[(K) - (KTS)]) * 40.0f));
                        ORAR[(K) - (KTS)] = NTU_EXPF((-(2.0f * ntu_sq(((ORA0[(K) - (KTS)] * NTU_PI) / 1.8E2f)))));
                        ORA1[(K) - (KTS)] = (((3.0f + (4.0f * ORAR[(K) - (KTS)])) + NTU_POWF(ORAR[(K) - (KTS)], 4.0f)) / 8.0f);
                        ORA2[(K) - (KTS)] = (((3.0f - (4.0f * ORAR[(K) - (KTS)])) + NTU_POWF(ORAR[(K) - (KTS)], 4.0f)) / 8.0f);
                        ORA3[(K) - (KTS)] = ((1.0f - NTU_POWF(ORAR[(K) - (KTS)], 4.0f)) / 8.0f);
                        SCALA[(K) - (KTS)] = NTU_THRD;
                        SCALB[(K) - (KTS)] = ((1.0f - SCALA[(K) - (KTS)]) / 2.0f);
                        HMLV[(K) - (KTS)] = NTU_POWF((NTU_RHOH / (((NTU_RHOW / HMLF[(K) - (KTS)]) - NTU_RHOW) + NTU_RHOH)), NTU_MLRA);
                        SCAW1[(K) - (KTS)] = (((((MIXA + (MIXB / HMLV[(K) - (KTS)])) + (MIXC * NTU_RHOH)) + (MIXD / ntu_sq(HMLV[(K) - (KTS)]))) + (MIXE * ntu_sq(NTU_RHOH))) + ((MIXF * NTU_RHOH) / HMLV[(K) - (KTS)]));
                        SCAFA[(K) - (KTS)] = (1.0f / (SCALA[(K) - (KTS)] + SCAW1[(K) - (KTS)]));
                        SCAFB[(K) - (KTS)] = (1.0f / (SCALB[(K) - (KTS)] + SCAW1[(K) - (KTS)]));
                        ZZHH[(K) - (KTS)] = ntu_fmax(NTU_ZXMIN, ((RADH[(K) - (KTS)] * (((ORA1[(K) - (KTS)] * ntu_sq(SCAFB[(K) - (KTS)])) + (((2.0f * ORA3[(K) - (KTS)]) * SCAFA[(K) - (KTS)]) * SCAFB[(K) - (KTS)])) + (ORA2[(K) - (KTS)] * ntu_sq(SCAFA[(K) - (KTS)])))) / (9.0f * SCAKW[(K) - (KTS)])));
                    } else {
                        ORA0[(K) - (KTS)] = 40.0f;
                        ORAR[(K) - (KTS)] = NTU_EXPF((-(2.0f * ntu_sq(((ORA0[(K) - (KTS)] * NTU_PI) / 1.8E2f)))));
                        LLMH[(K) - (KTS)] = NTU_LOGF(LAMH[(K) - (KTS)]);
                        LAH2[(K) - (KTS)] = NTU_LOGF((AFAH[(K) - (KTS)] + 2.0f));
                        FDBZH[(K) - (KTS)] = ((((237.91307f + (18.452167f * LAH2[(K) - (KTS)])) + (1.2560751f * ntu_sq(LAH2[(K) - (KTS)]))) - (0.06817821f * NTU_POWF(LAH2[(K) - (KTS)], 3.0f))) - (26.05205f * LLMH[(K) - (KTS)]));
                        ZZHH[(K) - (KTS)] = (NH3D[(K) - (KTS)] * NTU_POWF(10.0f, (((FDBZH[(K) - (KTS)] - 50.0f) / 10.0f) - 18.0f)));
                    }
                }
            }
//@ cloud
            EFRC3D[(K) - (KTS)] = ((AFAC[(K) - (KTS)] + 3.0f) / LAMC[(K) - (KTS)]);
//@ sum
        if (true) {
            if ((DIAGFLAG && (DO_RADAR_REF == 1))) {
                if ((((((ZZHR[(K) - (KTS)] + ZZHI[(K) - (KTS)]) + ZZHS[(K) - (KTS)]) + ZZHG[(K) - (KTS)]) + ZZHH[(K) - (KTS)]) >= NTU_ZXMIN)) {
                    DBZM3D[(K) - (KTS)] = ntu_fmax((-60.0f), (10.0f * NTU_LOG10F((1.0E18f * ((((ZZHR[(K) - (KTS)] + ZZHI[(K) - (KTS)]) + ZZHS[(K) - (KTS)]) + ZZHG[(K) - (KTS)]) + ZZHH[(K) - (KTS)])))));
                }
            }
        }
//@ end
