/*
 * Wet hail of the hrrr_next suite: gpuwm's own code, Apache License 2.0.
 *   - t04_step: wet growth, shedding and Bigg freezing of graupel and hail with variable density
 *   - tempo_columns_sb_flat: the S-band radar of the same spectra, hail swath fields and the largest diameter
 * 32-bit throughout, no #include.
 */


typedef struct {
    int nc;
    int nz;
    int band;
    float radar_alt_m;

    const float *T;
    const float *pressure;
    const float *rho;
    const float *z;
    const float *dz;
    const float *qv;
    const float *qc;
    const float *qr;
    const float *nr;
    const float *qs;
    const float *qi;
    const float *qg;
    const float *ng;
    const float *volg;
    const float *u;
    const float *v;
    const float *w;

    const float *x;
    const float *y;
    const float *area;

    float *fs;
    float *fg;
    float *zh;
    float *zv;
    float *zdr;
    float *kdp;
    float *cc;
    float *ldr;
    float *vt;
    float *vr;

    float *shi;
    float *mesh;
    float *posh;
    float *dmax;
    float *flash;
    float *fed;
    float *volume;
} TempoJob;

/*
 * wet hail T04
 * Variable-density graupel/hail, wet growth, shedding, Bigg freezing,
 * supercooled rain diagnostic, and column severe-hail diagnostics.
 *
 * Layout: float32 C-contiguous [nCells][nVertLevels].
 * Vertical index zero is the lowest model level.
 *
 * Prognostic quantities:
 *   T                 K
 *   qv,qc,qr,qg       kg/kg
 *   nc,nr,ng          particles/kg
 *   volg              L/kg
 *
 * Diagnostic quantities:
 *   rhog              kg/m^3
 *   vt                m/s, positive downward
 *   wet               dimensionless shedding fraction
 *   loft              kg/kg supercooled rain in updraft
 *   shed              kg/kg shed during this step
 *
 * Column diagnostics:
 *   shi               J/m/s
 *   mesh              mm
 *   posh              percent
 *   dmax              mm, number-distribution percentile
 *
 * Integration:
 *   Replace overlapping baseline collection/freezing tendencies.
 *   Supply environmental fields before the microphysical update.
 *   Recompute reflectivity after the update before calling t04_diag.
 *   Sedimentation and warm-layer melting are handled externally.
 */


namespace t04 {

constexpr float pi = 3.141592654f;
constexpr float t0 = 273.15f;
constexpr float lf = 334000.0f;
constexpr float lv = 2500000.0f;
constexpr float tiny = 1.0e-12f;
constexpr float ref = 1.184562f;

#define HDEV __device__ __forceinline__

HDEV float clip(float x, float a, float b)
{
    return fminf(b, fmaxf(a, x));
}

HDEV float cube(float x)
{
    return x * x * x;
}

/*
 * Stable evaluation of 1-exp(-x) for nonnegative x.
 * Preserve small freezing and collection probabilities.
 */
HDEV float frac(float x)
{
    return x < 0.01f
        ? x * (1.0f - x * (0.5f - x * 0.16666667f))
        : 1.0f - expf(-fminf(x, 69.0f));
}

HDEV float density(float q, float vol)
{
    return clip(
        1000.0f * q / fmaxf(vol, 1.0e-18f),
        100.0f,
        917.0f
    );
}

/*
 * Exponential TEMPO DSD:
 *
 *   N(D) = N0 exp(-lambda D)
 *   Mj   = N Gamma(j+1) lambda^(-j)
 *   q    = pi rho_particle N lambda^(-3)
 *
 * n is particles/kg.
 * air is kg/m^3.
 * Return inverse slope in metres.
 *
 * Retain v3.2.5 number initialization and MVD limits.
 */
HDEV float slopeInv(
    float q,
    float &n,
    float d,
    float air,
    bool rain)
{
    if (q <= tiny) {
        n = 0.0f;
        return 0.0f;
    }

    const float lo = 5.0e-5f / 3.672f;
    const float hi =
        __fdiv_rn(rain ? 0.0025f : 0.0254f, 3.672f);

    float s = n * air <= 1.0e-6f
        ? __fdiv_rn(rain ? 0.001f : 0.0015f, 3.672f)
        : powf(q / (pi * d * n), 1.0f / 3.0f);

    if (n * air <= 1.0e-6f || s < lo || s > hi) {
        s = clip(s, lo, hi);
        n = q / (pi * d * cube(s));
    }

    return s;
}

/*
 * Continuous TEMPO variable-density drag law.
 *
 *   v(D) = sqrt(rho_ref/rho_air) a D^b
 *
 *   a = [4 rho_g g / (3 C rho_ref)]^beta
 *   beta = 0.54698723555
 *   b    = 0.640961647
 *
 * Return velocity scale evaluated at D = lambda^-1.
 * Moment weighting is applied by the caller.
 */
HDEV float speed(float s, float d, float air)
{
    float a = powf(
        __fdiv_rn(4.0f * d * 9.8f, 3.0f * 0.5048434672f * ref),
        0.54698723555f
    );

    return sqrtf(ref / air)
         * a
         * powf(s, 0.640961647f);
}

/*
 * Bigg stochastic immersion freezing integrated over the
 * exponential rain distribution with Gauss-Laguerre quadrature.
 *
 *   P(D) = 1-exp[-B V(D) dt (exp(A cold)-1)]
 *
 *   A = 0.66 K^-1
 *   B = 100 m^-3 s^-1
 *
 * fn is the number fraction frozen.
 * fm is the mass fraction frozen.
 *
 * This computes the ensemble expectation, avoiding Monte Carlo
 * noise and preserving reproducibility between launches.
 */
HDEV void bigg(
    float s,
    float cold,
    float dt,
    float &fn,
    float &fm)
{
    const float x[12] = {
        0.11572212f,
        0.61175748f,
        1.51261027f,
        2.83375134f,
        4.59922764f,
        6.84452545f,
        9.62131684f,
        13.006055f,
        17.116855f,
        22.15109f,
        28.487967f,
        37.099121f
    };

    const float wt[12] = {
        0.264731371f,
        0.377759276f,
        0.244082011f,
        0.0904492222f,
        0.0201023812f,
        0.00266397354f,
        0.000203231593f,
        8.36505586e-6f,
        1.66849388e-7f,
        1.34239103e-9f,
        3.06160164e-12f,
        8.14807747e-16f
    };

    float h =
        __fdiv_rn(100.0f * dt
        * (expf(fminf(0.66f * cold, 26.0f)) - 1.0f)
        * pi * cube(s), 6.0f);

    fn = 0.0f;
    fm = 0.0f;

    #pragma unroll
    for (int j = 0; j < 12; ++j) {
        float v = cube(x[j]);
        float probability = wt[j] * frac(h * v);

        fn += probability;
        fm += __fdiv_rn(probability * v, 6.0f);
    }

    fm = clip(fm, 0.0f, 1.0f);
    fn = clip(fn, 0.0f, fm);
}

/*
 * One thread per MPAS cell-level.
 *
 * Environmental inputs must be finite, with positive temperature,
 * density and pressure. Hydrometeor fields are expected to contain
 * physical mixing ratios and number concentrations.
 */
extern "C" __global__
void t04_step(
    int count,
    float dt,
    const float *rho,
    const float *pres,
    const float *w,
    float *T,
    float *qv,
    float *qc,
    float *nc,
    float *qr,
    float *nr,
    float *qg,
    float *ng,
    float *volg,
    float *rhog,
    float *vt,
    float *wet,
    float *loft,
    float *shed)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= count) {
        return;
    }

    float air = fmaxf(rho[i], 0.001f);
    float p = fmaxf(pres[i], 1.0f);

    float temp = T[i];
    float cold = fmaxf(t0 - temp, 0.0f);

    float v = fmaxf(qv[i], 0.0f);
    float c = fmaxf(qc[i], 0.0f);
    float cn = fmaxf(nc[i], 0.0f);

    float r = qr[i] > tiny ? qr[i] : 0.0f;
    float rn = nr[i];

    float g = qg[i] > tiny ? qg[i] : 0.0f;
    float gn = ng[i];

    float d = g > 0.0f
        ? density(g, volg[i])
        : 100.0f;

    float vol = 1000.0f * g / d;

    float s = slopeInv(g, gn, d, air, false);
    float sr = slopeInv(r, rn, 1000.0f, air, true);

    float cp = 1004.0f * (1.0f + 0.887f * v);

    float frozen = 0.0f;
    float evap = 0.0f;
    float excess = 0.0f;
    float fw = 0.0f;

    if (cold > 0.0f && dt > 0.0f) {

        /*
         * Collection by an existing graupel/hail population.
         */
        if (g > 0.0f && c + r > tiny) {

            float u = speed(s, d, air);

            /*
             * Gamma(3+b)/Gamma(3).
             * Area-weighted collector velocity.
             */
            float imp = 1.947530094f * u;

            /*
             * Integrated projected area per air volume times dt.
             *
             * A = pi/4 M2 rho_air dt
             *   = pi/2 N lambda^-2 rho_air dt
             */
            float area =
                0.5f * pi * gn * s * s * air * dt;

            /*
             * Exponential sink integration guarantees that
             * collection cannot remove more cloud than exists.
             */
            float dc = c * frac(area * imp);

            float dr = 0.0f;
            float pr = 0.0f;

            if (r > 0.0f) {

                /*
                 * TEMPO rain mass-weighted fallspeed.
                 *
                 * v_r(D) = 4854 D exp(-195D)
                 */
                float y = 1.0f / (1.0f + 195.0f * sr);

                float vr =
                    sqrtf(ref / air)
                    * 4854.0f * 4.0f * sr
                    * cube(y) * y * y;

                /*
                 * Mean combined collision area for independent
                 * exponential collector and rain populations.
                 */
                float a = sr / s;

                pr = frac(
                    0.75f * area
                    * (1.0f + a + a * a)
                    * fabsf(imp - vr)
                );

                dr = r * pr;
            }

            float hit = dc + dr;

            if (hit > 0.0f) {

                /*
                 * Cloud-water volume-equivalent droplet radius
                 * in micrometres for the Macklin relation.
                 */
                float rc =
                    1.0e6f
                    * powf(
                        3.0f * c /
                        (4000.0f * pi * fmaxf(cn, 2.0f)),
                        1.0f / 3.0f
                    );

                float rim = clip(
                    110.0f * powf(rc * imp / cold, 0.76f),
                    100.0f,
                    917.0f
                );

                /*
                 * TEMPO thermophysical coefficients.
                 */
                float mu =
                    (1.718f
                     - 0.0049f * cold
                     - 1.2e-5f * cold * cold)
                    * 1.0e-5f;

                float k =
                    (5.69f - 0.0168f * cold)
                    * 1.0e-5f * 418.936f;

                float dv =
                    2.11e-5f
                    * powf(temp / t0, 1.94f)
                    * (101325.0f / p);

                /*
                 * Ventilated heat and vapor transfer.
                 * Representative collector diameter = 2/lambda.
                 */
                float re = air * 2.0f * s * imp / mu;

                float nu =
                    2.0f
                    + 0.6f * sqrtf(re)
                    * powf(cp * mu / k, 1.0f / 3.0f);

                float sh =
                    2.0f
                    + 0.6f * sqrtf(re)
                    * powf(mu / (air * dv), 1.0f / 3.0f);

                /*
                 * TEMPO calc_rslf evaluated at 273.15 K.
                 * Preserve the baseline saturation-pressure cap.
                 */
                float es = fminf(611.1388f, 0.15f * p);

                float deficit = fmaxf(
                    0.0f,
                    0.622f * es / (p - es) - v
                );

                /*
                 * Schumann-Ludlam heat balance.
                 *
                 * scale has units m s/kg.
                 * cooling has units J/kg air.
                 * potential has units kg/kg air.
                 *
                 * Heat extraction includes both ventilated
                 * conduction and warming collected cold water.
                 */
                float scale = pi * gn * s * dt;

                float cooling =
                    scale * nu * k * cold
                    + 4218.0f * cold * hit;

                float potential = fminf(
                    scale * sh * air * dv * deficit,
                    deficit
                );

                /*
                 * Wet growth:
                 *
                 *   Lf F = Qcool + Lv E
                 *   S    = A - F - E
                 *
                 * A is collected liquid, F freezes, E evaporates,
                 * and S returns to rain.
                 */
                if (cooling + lv * potential
                    < lf * (hit - potential)) {

                    evap = potential;
                    frozen = __fdiv_rn((cooling + lv * evap), lf);

                } else {

                    /*
                     * Sufficient heat transfer to eliminate the
                     * liquid film. Limit the evaporation sink to
                     * the amount required by the balance.
                     */
                    evap = clip(
                        __fdiv_rn((lf * hit - cooling), lv + lf),
                        0.0f,
                        hit
                    );

                    frozen = hit - evap;
                }

                /*
                 * Prevent this explicit phase-change step from
                 * warming the ambient parcel beyond freezing.
                 */
                frozen = fminf(
                    frozen,
                    __fdiv_rn((cp * cold + lv * evap), lf)
                );

                excess = fmaxf(
                    0.0f,
                    hit - evap - frozen
                );

                fw = clip(excess / hit, 0.0f, 1.0f);

                /*
                 * Prognostic volume update.
                 *
                 * Dry cloud rime uses Macklin density.
                 * Frozen collected rain uses dense ice.
                 * Wet accretion uses dense ice.
                 *
                 * Existing particle volume is preserved.
                 */
                float invD =
                    (dc / rim + __fdiv_rn(dr, 917.0f)) / hit;

                vol +=
                    1000.0f * frozen
                    * (excess > 0.0f
                       ? 1.0f / 917.0f
                       : invD);

                g += frozen;

                /*
                 * Remove collected donor populations.
                 */
                cn *= 1.0f - dc / fmaxf(c, 1.0e-30f);
                c -= dc;

                r -= dr;
                rn *= 1.0f - pr;
            }
        }

        /*
         * Bigg freezing is applied to residual rain before
         * reinjecting freshly shed liquid.
         *
         * This ordering avoids immediately freezing the same
         * liquid that the wet-growth solver just rejected.
         */
        float left = fmaxf(
            0.0f,
            cold - (lf * frozen - lv * evap) / cp
        );

        if (r > tiny && left > 0.0f) {

            float fn;
            float fm;

            bigg(sr, left, dt, fn, fm);

            float take = fminf(
                r * fm,
                __fdiv_rn(left * cp, lf)
            );

            /*
             * Retain the number-to-mass relationship from the
             * freezing probability integral when heat-limited.
             */
            float dn = fm > 0.0f
                ? rn * (fn / fm) * (take / r)
                : 0.0f;

            g += take;
            gn += dn;

            vol += __fdiv_rn(1000.0f * take, 917.0f);

            r -= take;
            rn -= dn;

            frozen += take;
        }

        /*
         * Shed liquid is represented by an exponential rain DSD
         * with a median volume diameter of 1.5 mm.
         *
         * q/N = pi rho_w lambda^-3
         */
        r += excess;

        rn += excess /
            (1000.0f * pi * cube(0.0015f / 3.672f));

        /*
         * Coupled vapor and latent heating.
         */
        temp += (lf * frozen - lv * evap) / cp;
        v += evap;
    }

    /*
     * Apply baseline prognostic zero-mass conventions.
     */
    if (g <= tiny) {
        g = 0.0f;
        vol = 0.0f;
    }

    if (r <= tiny) {
        r = 0.0f;
    }

    d = g > 0.0f
        ? density(g, vol)
        : 100.0f;

    s = slopeInv(g, gn, d, air, false);

    slopeInv(r, rn, 1000.0f, air, true);

    /*
     * Write all prognostic quantities exactly once.
     */
    T[i] = temp;
    qv[i] = v;

    qc[i] = c;
    nc[i] = c > 0.0f ? cn : 0.0f;

    qr[i] = r;
    nr[i] = rn;

    qg[i] = g;
    ng[i] = gn;
    volg[i] = 1000.0f * g / d;

    rhog[i] = d;

    /*
     * Gamma(4+b)/Gamma(4).
     * Mass-weighted terminal velocity.
     */
    vt[i] = g > 0.0f
        ? 2.36362746f * speed(s, d, air)
        : 0.0f;

    wet[i] = fw;

    /*
     * Supercooled-rain diagnostic for T02.
     * Actual vertical transport remains in MPAS dynamics.
     */
    loft[i] = temp < t0 && w[i] > 3.0f
        ? r
        : 0.0f;

    shed[i] = excess;
}

/*
 * One warp per MPAS column.
 * Launch with exactly 128 threads/block.
 *
 * z, dz                  m
 * dbz                    intrinsic horizontal reflectivity, dBZ
 * h0, h20                freezing and -20 C heights, m ASL
 * refZ                   reference altitude, m ASL
 *
 * h0, h20, refZ and outputs have length nCells.
 *
 * refZ should be radar altitude for radar-relative products or
 * terrain altitude for terrain-relative native model products.
 */
extern "C" __global__
void t04_diag(
    int cells,
    int nz,
    const float *z,
    const float *dz,
    const float *dbz,
    const float *rho,
    const float *qg,
    const float *ng,
    const float *volg,
    const float *h0,
    const float *h20,
    const float *refZ,
    float *shi,
    float *mesh,
    float *posh,
    float *dmax)
{
    int col = blockIdx.x * 4 + threadIdx.x / 32;
    int lane = threadIdx.x % 32;

    if (col >= cells) {
        return;
    }

    float base = h0[col];
    float span = h20[col] - base;

    float sum = 0.0f;
    float dm = 0.0f;

    for (int k = lane; k < nz; k += 32) {

        int i = col * nz + k;

        float q = qg[i];
        float d = density(q, volg[i]);

        /*
         * TEMPO mu_g = 0.
         *
         * P(D > Dmax) = exp(-lambda Dmax) = 0.0005
         *
         * Dmax_mm = 1000 ln(2000) / lambda
         */
        if (q >= 1.0e-6f && d >= 400.0f) {

            float n = ng[i];

            dm = fmaxf(
                dm,
                7600.90246f
                * slopeInv(q, n, d, rho[i], false)
            );
        }

        float Z = dbz[i];

        if (span > 0.0f && Z > 40.0f && dz[i] > 0.0f) {

            /*
             * Exact layer integral of the piecewise-linear
             * Witt temperature-height weighting function.
             */
            float mid = z[i] - base;

            float a = mid - 0.5f * dz[i];
            float b = mid + 0.5f * dz[i];

            float l = clip(a, 0.0f, span);
            float u = clip(b, 0.0f, span);

            float depth =
                (u - l) * 0.5f * ((l + u) / span)
                + fmaxf(0.0f, b - fmaxf(a, span));

            /*
             * Reflectivity weighting:
             * 0 at and below 40 dBZ.
             * Linear ramp from 40 to 50 dBZ.
             * 1 at and above 50 dBZ.
             */
            float wz =
                fminf(1.0f, (Z - 40.0f) * 0.1f);

            /*
             * SHI = 0.1 integral WT E_dot dz
             * E_dot = 5e-6 WZ 10^(0.084 Z)
             *
             * The conventional 0.1 factor combined with
             * 5e-6 is 5e-7.
             */
            sum +=
                5.0e-7f * depth * wz
                * powf(
                    10.0f,
                    0.084f * fminf(Z, 150.0f)
                );
        }
    }

    /*
     * Full-warp reduction.
     * Each inactive column returns as an entire warp.
     */
    for (int j = 16; j > 0; j >>= 1) {

        sum += __shfl_down_sync(
            0xffffffffu,
            sum,
            j
        );

        dm = fmaxf(
            dm,
            __shfl_down_sync(0xffffffffu, dm, j)
        );
    }

    if (lane == 0) {

        float threshold = fmaxf(
            20.0f,
            0.0575f * (base - refZ[col]) - 121.0f
        );

        shi[col] = sum;

        mesh[col] = 2.54f * sqrtf(sum);

        posh[col] = sum > 0.0f
            ? clip(
                50.0f
                + 29.0f * logf(sum / threshold),
                0.0f,
                100.0f
              )
            : 0.0f;

        dmax[col] = dm;
    }
}

#undef HDEV

} // namespace t04



namespace tempo_pol {

#define TP __device__ inline

constexpr float pi = 3.141592654f;

TP float sq(float x)
{
    return x*x;
}

TP float cube(float x)
{
    return x*x*x;
}

TP float clip(float x, float a=0.0f, float b=1.0f)
{
    return fminf(b,fmaxf(a,x));
}

// Complex amplitudes use positive imaginary extinction.
struct C {
    float r,i;
};

TP C operator+(C a,C b)
{
    return {a.r+b.r,a.i+b.i};
}

TP C operator-(C a,C b)
{
    return {a.r-b.r,a.i-b.i};
}

TP C operator*(C a,float b)
{
    return {a.r*b,a.i*b};
}

TP C operator*(C a,C b)
{
    return {
        a.r*b.r-a.i*b.i,
        a.r*b.i+a.i*b.r
    };
}

TP C conjz(C a)
{
    return {a.r,-a.i};
}

TP float norm2(C a)
{
    return sq(a.r)+sq(a.i);
}

TP C operator/(C a,C b)
{
    return (a*conjz(b))*
           (1.0f/fmaxf(norm2(b),1.e-30f));
}

// All mixing ratios in kg/kg.
// Number mixing ratios in #/kg.
// volg in L/kg.
// fs, fg, fh are liquid mass fractions.
struct State {
    float t,p,rho,qv,qc;
    float qr,nr,qs,qg,ng,volg;
    float fs,fg,fh;
};

// zh,zv in dBZ.
// zdr,ldr in dB.
// kdp in deg/km.
// ah,adp in dB/km.
// ze,zr,zs,zg,zhail in mm^6/m^3.
struct Result {
    float zh,zv,zdr,kdp,cc,ldr;
    float ah,adp,ze;
    float zr,zs,zg,zhail;
};

// n is integrated concentration in #/m^3.
// scale is inverse slope in mm.
// den is continuous particle density.
// bin is TEMPO's discrete mass-law density.
struct DSD {
    float n,scale,den,bin;
};

// TEMPO v3.2.5 gamma reconstruction for mu=0.
//
// M3 = 6*N*scale^3
// mass = pi*rho_particle*N*scale_m^3
// D0 = 3.672*scale
//
// Preserve TEMPO number reconstruction and MVD limits.
TP DSD gamma0(float mass,float n,float den,bool rain,bool continuous=false)
{
    float bin = rain
        ? 1000.0f
        : fmaxf(50.0f,
                100.0f*float(int(den*0.01f+0.5f)));

    if(continuous && !rain) bin=den;
    float d = n<=1.e-6f
        ? (rain ? 1.0f : 1.5f)
        : 3672.0f*powf(
            mass/(pi*bin*n),
            1.0f/3.0f);

    float s = __fdiv_rn(clip(
        d,
        rain ? 0.0375f : 0.05f,
        rain ? 2.5f : 25.4f
    ), 3.672f);

    return {
        mass*1.e9f/(pi*bin*cube(s)),
        s,
        den,
        bin
    };
}

// TEMPO thermo_vars melting prefactor.
// calc_rslf is evaluated at the freezing point.
TP float heat(State a)
{
    float t = a.t-273.15f;

    // TEMPO's calc_rslf at 273.15 K, Pa: a constant.
    float e = fminf(0.15f*a.p, 611.1388f);

    float deficit = fmaxf(
        0.0f,
        0.622f*e/(a.p-e)-fmaxf(a.qv,1.e-10f)
    );

    return t*(5.69f+0.0168f*t)*1.e-5f*418.936f
        -2.5e6f*2.11e-5f
        *powf(__fdiv_rn(a.t, 273.15f),1.94f)
        *(101325.0f/a.p)*deficit;
}

// TEMPO v3.2.5 compute_hail_fraction.
//
// Returns qh, not the auxiliary melting-only hail fraction.
// The baseline initializes qh to zero below the main
// 0.5 g/kg graupel threshold.
TP float hail_mass(State a,DSD g)
{
    float q = a.qg;
    float b = g.bin;
    float d = 3.672f*g.scale;
    float t = a.t-273.15f;

    if(b<350.0f || q<=5.e-4f)
        return 0.0f;

    float h = clip(
        clip(
            expf(12.0f*(__fdiv_rn(b, 1070.0f))-9.9f)+0.1f,
            0.1f,1.0f
        )+0.1f*fmaxf(d-2.0f,0.0f),
        0.2f,0.5f
    );

    if(a.qr+a.qc>0.001f) {
        if(q>0.001f && b>699.0f)
            h+=0.2f;
    }
    else if(b<699.0f && q>0.005f) {
        h=fminf(h,0.0005f/q);
    }

    if(b>=749.0f && t>0.0f && heat(a)>1.e-15f) {
        h = d>2.0f
            ? clip(
                fminf(
                    h+1.0f-1.0f/(1.0f+expf(t-5.0f)),
                    0.8f+(d-6.0f)*0.1f
                ),
                0.0f,0.8f
            )
            : 0.0f;
    }

    return q*h;
}

// Jensen et al. hail intercept used by hail_check_and_update.
// The highest decoded TEMPO density bin is 800 kg/m^3.
TP DSD hail(float mass)
{
    float n0 = clip(
        powf(
            10.0f,
            3.0f+(2.0f/7.0f)*
            (log10f(fmaxf(mass,1.e-9f))+8.0f)
        ),
        100.0f,1.e6f
    );

    float s = 1000.0f*
        powf(mass/(pi*800.0f*n0),0.25f);

    return {
        n0*s*0.001f,
        s,
        800.0f,
        800.0f
    };
}

// Field et al. (2005) empirical moment coefficients.
// Return r=log10(a), i=b for M_m=a*M_ref^b.
// Both cubic-in-temperature coefficients are zero.
TP C field(float t,float m)
{
    return {
        5.065339f
        -0.062659f*t
        -3.032362f*m
        +0.029469f*t*m
        -0.000285f*t*t
        +0.31255f*m*m
        +0.000204f*t*t*m
        +0.003199f*t*m*m
        -0.015952f*m*m*m,

        0.476221f
        -0.015896f*t
        +0.165977f*m
        +0.007468f*t*m
        -0.000141f*t*t
        +0.060366f*m*m
        +0.000079f*t*t*m
        +0.000594f*t*m*m
        -0.003577f*m*m*m
    };
}

// TEMPO snow_moments inversion.
// m2 = rs/am_s in SI.
// Return M3/M2 in mm.
TP float snow_scale(float m2,float t)
{
    C a=field(t,2.0f);
    C b=field(t,3.0f);

    return 1000.0f*powf(
        10.0f,
        b.r+b.i*(log10f(m2)-a.r)/a.i
        -log10f(m2)
    );
}

// Brandes et al. (2002), equivalent diameter in mm.
TP float rain_axis(float d)
{
    d=fminf(d,8.0f);

    return clip(
        0.9951f+d*(
            0.0251f+d*(
                -0.03644f+d*(
                    0.005303f-0.0002492f*d
                )
            )
        ),
        0.5f,1.0f
    );
}

// Species index
// 0 rain, 1 snow, 2 graupel, 3 hail.
//
// Ryzhkov-style melting shape evolution.
// Snow uses a dry aggregate axis ratio of 0.6.
TP float axis(int j,float d,float f,float water)
{
    if(j==0)
        return water;

    if(j==1)
        return 0.6f+f*(water-0.6f);

    float r=fmaxf(0.8f,1.0f-0.02f*d);

    if(f<=0.2f)
        return r-5.0f*f*(r-0.8f);

    if(f<=0.8f)
        return 0.88f-0.4f*f;

    return 0.56f+5.0f*(f-0.8f)*(water-0.56f);
}

// Seven angular moments at horizontal incidence.
//
// Independent, zero-mean Gaussian in-plane and
// out-of-plane angular deviations.
//
// a1 = E[n_v^2]
// a2 = E[n_h^2]
// a3 = E[n_v^4]
// a4 = E[n_h^4]
// a5 = E[n_h^2*n_v^2]
// a6 = E[n_h*n_v]
// a7 = a1-a2
struct Ang {
    float a1,a2,a3,a4,a5,a6,a7;
};

TP Ang angles(float deg)
{
    float r=expf(-2.0f*sq(__fdiv_rn(deg*pi, 180.0f)));
    float u=sq(sq(r));

    float c=0.5f*(1.0f+r);
    float s=1.0f-c;
    float k=(3.0f+4.0f*r+u)*0.125f;

    return {
        c*c,
        c*s,
        k*k,
        k*(3.0f-4.0f*r+u)*0.125f,
        k*(1.0f-u)*0.125f,
        0.0f,
        c*r
    };
}

// Single-relaxation liquid-water dielectric model.
// tau polynomial represents 2*pi*relaxation_time.
TP C water_eps(float t,float ghz)
{
    t=clip(t,-20.0f,40.0f);

    float es=87.9144f+t*(
        -0.404399f+t*(
            0.000958726f-0.00000132802f*t
        )
    );

    float tau=1.1109e-10f+t*(
        -3.824e-12f+t*(
            6.938e-14f-5.096e-16f*t
        )
    );

    float x=ghz*1.e9f*tau;
    float k=(es-4.9f)/(1.0f+x*x);

    return {4.9f+k,x*k};
}

// Minor-axis electrostatic depolarization factor.
// Series expansion avoids spherical cancellation.
TP float depol(float r)
{
    float z=1.0f/(r*r)-1.0f;

    if(z<0.01f) {
        return __fdiv_rn(1.0f, 3.0f)+
            z*(2.0f/15.0f-__fdiv_rn(z*2.0f, 35.0f));
    }

    float e=sqrtf(z);

    return (1.0f+z)*
           (e-atan2f(e,1.0f))/(z*e);
}

// Electrostatic confocal coated spheroid.
//
// core  = complex core permittivity
// shell = complex coating permittivity
// u     = core/outer volume
// li    = core depolarization factor
// lo    = outer depolarization factor
//
// Normalize to the conventional sphere dielectric factor.
TP C coated(C core,C shell,float u,float li,float lo)
{
    C one={1.0f,0.0f};
    C delta=core-shell;

    C a=shell+delta*(li-u*lo);
    C b=(shell-one)*a+shell*delta*u;

    return b/(a+b*lo)*(1.0f/3.0f);
}

struct Amp {
    C bh,bv;
    C fh,fv;
};

// Radiation-reaction correction to dipole polarizability.
// Amplitudes are in mm.
TP C dynamic_amp(C k,float x,float scale)
{
    C a=k*(0.66666667f*cube(x));

    return k*scale/C{
        1.0f+a.i,
        -a.r
    };
}

// Rayleigh-Gans-Debye coated oblate spheroid.
//
// d   = dry geometric equivalent diameter in mm
// den = effective dry density in kg/m^3
// f   = melt mass fraction
// wave= radar wavelength in mm
//
// Porosity collapse and the large-ice damping envelope
// are empirical forward-model closures.
TP Amp scatter(
    int j,
    float d,
    float den,
    float f,
    float wave,
    C w
)
{
    // Water-equivalent diameter cubed.
    float v=cube(d)*den*0.001f;

    // Outer particle volume, omitting the common pi/6.
    float vol=v+
        (fmaxf(cube(d),__fdiv_rn(v*1000.0f, 890.0f))-v)
        *sq(sq(1.0f-f));

    // Preserve sufficient volume for remaining solid ice.
    vol=fmaxf(
        vol,
        v*(f+__fdiv_rn((1.0f-f)*1000.0f, 890.0f))
    );

    float u=(j==0 || f>=0.99999f) ? 0.0f : clip(1.0f-f*v/vol);

    float ice=clip(
        (1.0f-f)*v*1000.0f/
        (890.0f*fmaxf(u*vol,1.e-25f))
    );

    C one={1.0f,0.0f};
    C ei={3.17f,0.001f};

    // Maxwell-Garnett ice inclusions in an air host.
    C p=(ei-one)/(ei+one*2.0f)*ice;
    C core=(one+p*2.0f)/(one-p);

    float r=axis(
        j,d,f,
        rain_axis(powf(v,1.0f/3.0f))
    );

    float lo=depol(r);
    float li=lo;

    // Confocal inner spheroid.
    //
    // y^3+(1-r^2)*y-u*r=0
    //
    // Outer equatorial semi-axis normalized to unity.
    float b_conf=1.0f-r*r;
    if(u>1.e-5f && u<0.99999f && b_conf>1.e-6f) {
        float y=r;

        for(int i=0;i<7;++i) {
            y=(2.0f*cube(y)+u*r)/
              (3.0f*y*y+b_conf);
        }

        li=depol(y/sqrtf(y*y+b_conf));
    }

    C kh=coated(
        core,w,u,
        0.5f*(1.0f-li),
        0.5f*(1.0f-lo)
    );

    C kv=coated(core,w,u,li,lo);

    float x=pi*powf(vol,1.0f/3.0f)/wave;
    float scale=0.5f*sq(pi/wave)*vol;

    C h=dynamic_amp(kh,x,scale);
    C z=dynamic_amp(kv,x,scale);

    // Backscatter form factor evaluated along the
    // equatorial propagation direction.
    float q=2.0f*x*powf(r,-1.0f/3.0f);

    float form;
    if(q<0.5f) {
        float y=q*q;
        form=1.0f+y*(-0.1f+y*(1.0f/280.0f-__fdiv_rn(y, 15120.0f)));
    } else {
        float sn,cs;
        __sincosf(q,&sn,&cs);
        form=3.0f*(sn-q*cs)/cube(q);
    }

    // Suppress the unphysical Rayleigh D^6 tail for
    // large graupel and hail. Smooth through 10 mm.
    if(j>=2) {
        form/=sqrtf(
            1.0f+
            sq(sq(fmaxf(d-10.0f,0.0f)/16.0f))
        );
    }

    return {
        h*form,
        z*form,
        h,
        z
    };
}

// Integrated scattering powers and complex covariance.
struct Sum {
    float h,v,x;
    C hv,fw,df;
};

// 16-point Gauss-Laguerre integration.
//
// For gamma0, x=lambda*D and the exp(-x) factor is
// already included in the quadrature weights.
//
// For Field mode 2, the additional factor is
// (x/lam1)^mu_s.
TP void integrate(
    Sum& s,
    int j,
    DSD a,
    float f,
    float wave,
    C w,
    float mu
)
{
    const float nodes[16]={
        0.0876494105f,
        0.462696329f,
        1.14105777f,
        2.12928365f,
        3.43708663f,
        5.07801861f,
        7.07033854f,
        9.43831434f,
        12.2142234f,
        15.4415274f,
        19.1801569f,
        23.5159057f,
        28.5787297f,
        34.5833987f,
        41.9404526f,
        51.7011603f
    };

    const float weights[16]={
        0.206151715f,
        0.331057855f,
        0.265795778f,
        0.136296934f,
        0.0473289287f,
        0.0112999001f,
        0.00184907094f,
        0.000204271915f,
        1.48445869e-05f,
        6.82831933e-07f,
        1.88102484e-08f,
        2.86235024e-10f,
        2.12707903e-12f,
        6.297967e-15f,
        5.0504737e-18f,
        4.16146237e-22f
    };

    // Translate the binned TEMPO diameter to continuous
    // physical density while retaining particle mass.
    if(j==2) {
        a.scale*=powf(
            a.bin/a.den,
            1.0f/3.0f
        );
    }

    Ang b=angles(
        10.0f+(1.0f-f)*(
            j==1 ? 10.0f :
            j==2 ? 30.0f :
                   45.0f
        )
    );

    // Empirical unresolved differential backscatter
    // phase standard deviation in radians.
    // Gaussian phase averaging preserves positive
    // semidefinite covariance.
    float spread=(
        j==1 ? 0.49f :
        j==0 ? 0.0f :
               0.28f
    )*4.0f*f*(1.0f-f);

    float coh=expf(-0.5f*sq(spread));

    #pragma unroll 1
    for(int i=0;i<16;++i) {
        float d=nodes[i]*a.scale;
        float n=weights[i]*a.n;

        if(mu>0.0f)
            n*=powf(__fdiv_rn(nodes[i], 3.29f),mu);

        // Snow mass law m=0.069*D_m^2.
        // Equivalent density = 414/(pi*D_mm).
        Amp m=scatter(
            j,d,
            j==1 ? 414.0f/(pi*d) : a.den,
            f,wave,w
        );

        C delta=m.bv-m.bh;
        C c=delta*conjz(m.bh);

        float h=norm2(m.bh);
        float z=norm2(delta);

        s.h+=n*(
            h+2.0f*b.a2*c.r+b.a4*z
        );

        s.v+=n*(
            h+2.0f*b.a1*c.r+b.a3*z
        );

        s.x+=n*b.a5*z;

        s.hv=s.hv+C{
            h+(b.a1+b.a2)*c.r+b.a5*z,
            -b.a7*c.i
        }*(n*coh);

        s.fw=s.fw+(
            m.fh+(m.fv-m.fh)*b.a2
        )*n;

        s.df=s.df+(
            m.fh-m.fv
        )*(n*b.a7);
    }
}

TP float db(float z)
{
    return 10.0f*log10f(fmaxf(1.e-10f,z));
}

// S-band NEXRAD-realistic diagnostic helpers (32-bit). All powers linear mm^6/m^3.
TP float rise(float x,float lo,float hi)
{
    float a=clip((x-lo)/(hi-lo));
    return a*a*(3.0f-2.0f*a);
}

TP float snow_add(float s,float z,float rho,float qs,float qc,
                  float qr,float qg,float t,float f,float env)
{
    if(s<=0.0f || qs<=1.e-12f || env<=0.0f || z>=3000.0f)
        return 0.0f;
    float m=rho*qs;
    float w=clip(env)*rise(m,2.e-5f,8.e-5f)
        *rise(t,-32.0f,-17.0f)*(1.0f-rise(t,2.0f,5.0f))
        *(1.0f-rise((qr+qg)/qs,0.25f,1.25f))
        *(1.0f-rise(f,0.30f,1.0f));
    float rim=fmaxf(rise(qc,1.e-5f,2.e-4f)*(1.0f-rise(t,-2.0f,0.0f)),
                    rise(qg/qs,0.01f,0.25f))*rise(t,-22.0f,-12.0f);
    float agg=9.80e8f*powf(m,1.75f)*(1.0f+0.25f*rim);
    float dry=0.176f/0.93f;
    float bb=(256.0f/27.0f)*f*cube(1.0f-f)*rise(t,-2.0f,0.0f);
    float wet=dry+(0.81f-dry)*f+(1.50f-0.40f*rim)*bb;
    float d=fmaxf(0.0f,agg*(wet/dry)-s);
    float room=3000.0f-z;
    return w*d*room*rsqrtf(d*d+room*room);
}

// Common H,V power gain above 55 dBZ (unit slope at 55 dBZ, asymptote 62.7875 dBZ).
TP float core_gain(float z)
{
    if(z<=316227.75f) return 1.0f;
    float d=z-316227.75f;
    return (316227.75f+d*rsqrtf(1.0f+sq(__fdiv_rn(d, 1583772.25f))))/z;
}

TP float hail_s(State a,DSD g)
{
    float q=a.qg,r=g.den,d=3.672f*g.scale,t=a.t-273.15f;
    float h=clip(expf(__fdiv_rn(12.0f*r, 1070.0f)-9.9f)+0.1f
                 +0.1f*fmaxf(d-2.0f,0.0f),0.2f,0.5f);
    float l=rise(a.qr+a.qc,8.e-4f,1.2e-3f);
    float b=rise(r,650.0f,750.0f);
    h+=0.2f*l*b*rise(q,8.e-4f,1.2e-3f);
    h+=(1.0f-l)*(1.0f-b)*rise(q,0.004f,0.006f)
        *(fminf(h,5.e-4f/q)-h);
    float hot=rise(r,700.0f,800.0f)*rise(t,0.0f,1.0f)
             *rise(heat(a),0.0f,0.02f);
    float hw=rise(d,1.5f,2.5f)*clip(fminf(h+1.0f/(1.0f+expf(5.0f-t)),
                                      0.2f+0.1f*d),0.0f,0.8f);
    return q*rise(q,4.e-4f,6.e-4f)*rise(r,300.0f,400.0f)*(h+hot*(hw-h));
}

// Primary reusable point operator.
//
// band=0 S, 107 mm
// band=1 C,  53 mm
// band=2 X,  32 mm
//
// Inputs must be finite and physically valid.
// Caller supplies positive air density and pressure.
TP Result tempo_pol_point_f32(State a,int band,int mode,float env)
{
    bool modern=band==0 && mode!=0;
    Sum snow={};
    float wave=band==0
        ? 107.0f
        : band==1 ? 53.0f : 32.0f;

    float ghz=band==0
        ? 2.8f
        : band==1 ? 5.6f : 9.4f;

    float k=__fdiv_rn(4.0f*sq(sq(__fdiv_rn(wave, pi))), 0.93f);

    Sum s={};
    Result o={};

    C w=water_eps(a.t-273.15f,ghz);
    C cold=water_eps(0.0f,ghz);

    // Rain.
    if(a.qr>1.e-12f) {
        integrate(
            s,0,
            gamma0(
                a.rho*a.qr,
                a.rho*a.nr,
                1000.0f,true
            ),
            1.0f,wave,w,0.0f
        );

        o.zr=k*s.h;
    }

    // Field bimodal snow.
    if(a.qs>1.e-12f) {
        float m=__fdiv_rn(a.rho*a.qs, 0.069f);

        float l=snow_scale(
            m,
            fminf(-0.1f,a.t-273.15f)
        );

        float n=m*sq(1000.0f/l);

        Sum& sn=modern ? snow : s;
        sn.h=0.0f;

        integrate(
            sn,1,
            {
                __fdiv_rn(n*490.6f, 20.78f),
                __fdiv_rn(l, 20.78f),
                0.0f,0.0f
            },
            clip(a.fs),wave,cold,0.0f
        );

        integrate(
            sn,1,
            {
                __fdiv_rn(n*17.46f, 3.29f),
                __fdiv_rn(l, 3.29f),
                0.0f,0.0f
            },
            clip(a.fs),wave,cold,0.6357f
        );

        o.zs=k*sn.h;
    }

    // TEMPO graupel and diagnostic hail partition.
    if(a.qg>1.e-12f) {
        float q=a.qg;

        float r=clip(
            1000.0f*q/fmaxf(a.volg,1.e-18f),
            50.0f,800.0f
        );

        DSD g=gamma0(
            a.rho*q,
            a.rho*a.ng,
            r,false,modern
        );

        float qh=modern ? hail_s(a,g) : hail_mass(a,g);

        if(qh>1.e-12f) {
            DSD b=hail(qh*a.rho);
            if(modern) {
                float h=qh/q,u=h*(__fdiv_rn(r, 800.0f)),d=3.672f*g.scale;
                float lo=fmaxf(u*cube(__fdiv_rn(d, 25.4f)),
                               1.0f-(1.0f-u)*cube(__fdiv_rn(d, 0.05f)));
                float v=clip(b.n/g.n,lo,u);
                float rg=r*(1.0f-h)/(1.0f-u);
                b={g.n*v,g.scale*cbrtf(u/v),800.0f,800.0f};
                g={g.n*(1.0f-v),g.scale*cbrtf((1.0f-u)/(1.0f-v)),rg,rg};
            }

            s.h=0.0f;

            integrate(
                s,3,b,
                clip(a.fh),wave,cold,0.0f
            );

            o.zhail=k*s.h;

            if(!modern) {
                r=clip((q-qh)/(q/r-__fdiv_rn(qh, 800.0f)),50.0f,800.0f);
                g=gamma0(a.rho*(q-qh),g.n-b.n,r,false);
            }
        }

        s.h=0.0f;

        integrate(
            s,2,g,
            clip(a.fg),wave,cold,0.0f
        );

        o.zg=k*s.h;
    }

    if(modern) {
        if(o.zs>0.0f) {
            float add=snow_add(o.zs,o.zr+o.zs+o.zg+o.zhail,
                a.rho,a.qs,a.qc,a.qr,a.qg,a.t-273.15f,clip(a.fs),
                mode==2 ? env : 0.0f);
            float g=1.0f+add/o.zs;
            o.zs+=add;
            s.v+=snow.v*g;
            s.x+=snow.x*g;
            s.hv=s.hv+snow.hv*g;
            s.fw=s.fw+snow.fw;
            s.df=s.df+snow.df;
        }
        float g=core_gain(o.zr+o.zs+o.zg+o.zhail);
        o.zr*=g; o.zs*=g; o.zg*=g; o.zhail*=g;
        s.v*=g; s.x*=g; s.hv=s.hv*g;
    }
    // Species powers combine incoherently.
    o.ze=o.zr+o.zs+o.zg+o.zhail;

    s.h=o.ze/k;

    o.zh=fmaxf(-35.0f,db(o.ze));
    o.zv=fmaxf(-35.0f,db(k*s.v));

    o.zdr=o.zh-o.zv;
    o.ldr=-60.0f;

    if(s.h>0.0f && s.v>0.0f) {
        o.ldr=fmaxf(-60.0f,db(s.x/s.h));

        o.cc=clip(
            sqrtf(
                norm2(
                    s.hv*(
                        1.0f/(sqrtf(s.h)*sqrtf(s.v))
                    )
                )
            )
        );
    }

    // Forward-scattering propagation terms.
    // Amplitudes and wavelength are both in mm.
    o.kdp=(0.18f/pi)*wave*s.df.r;
    o.ah=0.00868588964f*wave*s.fw.i;
    o.adp=0.00868588964f*wave*s.df.i;

    return o;
}

TP Result tempo_pol_point_f32(State a,int band)
{
    return tempo_pol_point_f32(a,band,1,0.0f);
}

#undef TP

} // namespace tempo_pol

using tempo_pol::tempo_pol_point_f32;


namespace {

/*
 * Field et al. snow moment coefficients.
 * Source: tempo_constants_exact.json
 */
__constant__ float sa[10] = {
    5.065339f,
    -0.062659f,
    -3.032362f,
    0.029469f,
    -0.000285f,
    0.31255f,
    0.000204f,
    0.003199f,
    0.0f,
    -0.015952f
};

__constant__ float sb[10] = {
    0.476221f,
    -0.015896f,
    0.165977f,
    0.007468f,
    -0.000141f,
    0.060366f,
    0.000079f,
    0.000594f,
    0.0f,
    -0.003577f
};

/*
 * Exact nine-bin decoded TEMPO table.
 * Highest tabulated density is 800 kg/m^3.
 */
__constant__ float dens[9] = {
    50.0f, 100.0f, 200.0f,
    300.0f, 400.0f, 500.0f,
    600.0f, 700.0f, 800.0f
};

__constant__ float av[9] = {
    45.917381f,
    67.086739f,
    98.015846f,
    122.353378f,
    143.204224f,
    161.794724f,
    178.762115f,
    194.488785f,
    209.225876f
};

#define D __device__ __forceinline__

D float sq(float x)
{
    return x * x;
}

D float clip(float x, float a = 0.0f, float b = 1.0f)
{
    return fminf(b, fmaxf(a, x));
}

/*
 * Polynomial order follows snow_moments in tempo_v325.py.
 */
D float poly(const float *p, float t, float n)
{
    return p[0]
        + t * (p[1] + t * (p[4] + t * p[8]))
        + n * (
            p[2]
            + t * (p[3] + t * p[6])
            + n * (p[5] + t * p[7] + n * p[9])
        );
}

D float moment(float t, float n, float logm)
{
    return expf(
        2.302585093f * poly(sa, t, n)
        + poly(sb, t, n) * logm
    );
}

struct Drop {
    float scale;
    float N;
    float Z;
};

/*
 * Exponential DSD in millimetres.
 *
 * s = 1000/lambda
 * m = pi*rho_particle*N*s^3*1e-9
 * Z = 720*N*s^6
 *
 * Eliminating N from the final expression avoids small SI moments.
 */
D Drop drop(
    float m,
    float N,
    float density,
    bool rain
)
{
    if (m <= 0.0f) {
        return {0.0f, 0.0f, 0.0f};
    }

    const float a = 3.14159274f * density * 1.0e-9f;

    float d = N <= 1.0e-6f
        ? (rain ? 1.0f : 1.5f)
        : 3.672f * powf(m / (a * N), 1.0f / 3.0f);

    const float s = __fdiv_rn(clip(
        d,
        rain ? 0.0375f : 0.05f,
        rain ? 2.5f : 25.4f
    ), 3.672f);

    const float s3 = s * s * s;

    return {
        s,
        m / (a * s3),
        720.0f * (m / a) * s3
    };
}

/*
 * Reflectivity-weighted bimodal snow fallspeed.
 * Snow mass varies as D^2, so radar weighting uses D^4.
 *
 * Gamma(5.55)   = 56.747805...
 * Gamma(6.1857) = 165.241788...
 * Gamma(5)      = 24
 * Gamma(5.6357) = 65.252112...
 */
D float vsnow(float x)
{
    const float a = 20.78f + 100.0f * x;
    const float b = 3.29f + 100.0f * x;

    const float num =
        490.6f * 56.747805f * powf(a, -5.55f)
        + 17.46f * 165.24179f * powf(b, -6.1857f);

    const float den =
        490.6f * 24.0f * powf(20.78f, -5.0f)
        + 17.46f * 65.25211f * powf(3.29f, -5.6357f);

    return 40.0f * powf(x, 0.55f) * num / den;
}

/*
 * Iterative wet-bulb diagnostic in Celsius.
 * Pressure in Pa, vapor mixing ratio in kg/kg.
 */
D float wet(float t, float p, float q)
{
    float b = t;

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float e =
            611.2f * expf(17.67f * b / (b + 243.5f));

        const float r = fmaxf(1.0f, p - e);
        const float s = 0.622f * e / r;

        b = clip(
            b - (b - t + 2490.04f * (s - q))
            / (
                1.0f
                + 2490.04f * s * p / r
                * 4302.645f / sq(b + 243.5f)
            ),
            -100.0f,
            t
        );
    }

    return b;
}

constexpr unsigned mask = 0xffffffffu;

/*
 * Top-down inclusive warp scan.
 *
 * Each level represents a saturating affine transformation:
 *
 * f(x) = clamp(x + delta, lo, hi)
 *
 * Composition remains in the same family, allowing a five-stage
 * parallel prefix scan for a tile of 32 vertical levels.
 *
 * Empty hydrometeor levels reset the corresponding trajectory.
 */
D float melt(
    float delta,
    bool present,
    int l,
    float &carry
)
{
    float lo = 0.0f;
    float hi = present ? 1.0f : 0.0f;

    #pragma unroll
    for (int j = 1; j < 32; j *= 2) {
        const float d =
            __shfl_up_sync(mask, delta, j);

        const float a =
            __shfl_up_sync(mask, lo, j);

        const float b =
            __shfl_up_sync(mask, hi, j);

        if (l >= j) {
            const float u = clip(a + delta, lo, hi);
            const float v = clip(b + delta, lo, hi);

            lo = u;
            hi = v;
            delta += d;
        }
    }

    const float f = clip(carry + delta, lo, hi);

    carry = __shfl_sync(mask, f, 31);

    return f;
}

template<bool peak = false>
D float reduce(float a)
{
    #pragma unroll
    for (int j = 16; j > 0; j /= 2) {
        const float b = __shfl_down_sync(mask, a, j);

        a = peak ? fmaxf(a, b) : a + b;
    }

    return a;
}

#undef D

} // namespace

#define READ(name) (k >= 0 ? __ldg(j.name + i) : 0.0f)

/*
 * Four warps per block.
 * One warp owns an entire MPAS column.
 *
 * Levels are traversed from model top to surface.
 * Each warp accesses contiguous descending memory addresses.
 * No global intermediate diagnostic arrays are required.
 */
__device__ __forceinline__
void tempo_columns_impl(TempoJob j, int mode, float blend)
{
    const int l = threadIdx.x & 31;

    const int c =
        blockIdx.x * 4 + (threadIdx.x >> 5);

    if (c >= j.nc) {
        return;
    }

    const float X = __ldg(j.x + c);
    const float Y = __ldg(j.y + c);
    const float A = __ldg(j.area + c) * 1.0e-6f;

    const float wave =
        j.band == 0
        ? 107.0f
        : (j.band == 1 ? 53.0f : 32.0f);

    float env = 0.0f;
    if (mode == 2) {
        const int i0 = c * j.nz;
        const float t0 = __ldg(j.T + i0) - 273.15f;
        const float h0 = __ldg(j.z + i0) - 0.5f * __ldg(j.dz + i0);
        env = tempo_pol::rise(t0, 6.0f, 14.0f)
            * (1.0f - tempo_pol::rise(h0, 800.0f, 1800.0f));
    }
    float ground = 0.0f;

    float cs = 0.0f;
    float cg = 0.0f;

    float H = 0.0f;
    float M = 0.0f;
    float F = 0.0f;
    float V = 0.0f;
    float h0 = 0.0f;

    for (int top = j.nz - 1; top >= 0; top -= 32) {
        const int k = top - l;
        const int i = c * j.nz + (k >= 0 ? k : 0);

        const float t = READ(T) - 273.15f;
        const float r = k >= 0 ? READ(rho) : 1.0f;
        const float dz = READ(dz);
        const float z = READ(z);

        float qr = READ(qr);
        float qs = READ(qs);
        float qg = READ(qg);

        const float w = READ(w);

        qr = qr > 1.0e-12f ? qr : 0.0f;
        qs = qs > 1.0e-12f ? qs : 0.0f;
        qg = qg > 1.0e-12f ? qg : 0.0f;

        const float rf = sqrtf(1.184562f / r);

        const float g = clip(
            1000.0f * qg / fmaxf(READ(volg), 1.0e-18f),
            50.0f,
            800.0f
        );

        const int b =
            (int)fminf(8.0f, 0.01f * g + 0.5f);

        Drop R = drop(
            r * qr,
            r * READ(nr),
            1000.0f,
            true
        );

        const Drop G = drop(
            r * qg,
            r * READ(ng),
            dens[b],
            false
        );

        /*
         * Reflectivity-weighted rain speed:
         * av * 7/lambda * (lambda/(lambda+fv))^8.
         */
        const float ur =
            rf * 4854.0f * 7.0f
            * 0.001f * R.scale
            * powf(1.0f + 0.195f * R.scale, -8.0f);

        /*
         * Gamma(7+bv_g)/Gamma(7) = 3.42444249...
         */
        const float ug =
            rf * av[b]
            * powf(g / dens[b], 0.546987236f)
            * 3.4244425f
            * powf(0.001f * G.scale, 0.64096165f);

        float us = 0.0f;
        float S = 0.0f;
        float x = 0.001f;

        if (qs > 1.0e-12f) {
            const float tc = fminf(-0.1f, t);
            const float m = __fdiv_rn(r * qs, 0.069f);

            const float lm =
                (logf(m)
                 - 2.302585093f * poly(sa, tc, 2.0f))
                / poly(sb, tc, 2.0f);

            x = clip(
                moment(tc, 3.0f, lm) / m,
                1.0e-5f,
                0.05f
            );

            us = rf * vsnow(x);

            S = 1.0e18f
                * sq(6.0f * 0.069f /
                     (3.14159274f * 900.0f))
                * moment(tc, 4.0f, lm);
        }

        /*
         * Stage 1: ventilated melting and refreezing.
         */
        const float tw =
            (S > 0.0f || G.N > 0.0f)
            ? wet(t, READ(pressure), READ(qv))
            : 0.0f;

        const float ds = clip(x, 0.0002f, 0.01f);

        const float dg =
            fmaxf(0.0001f, 0.003672f * G.scale);

        const float heat =
            __fdiv_rn(3.14159274f * 0.024f * tw * dz, 334000.0f);

        const float carry_in = cs;
        const float df = heat
            * (2.0f + 0.6f * sqrtf(__fdiv_rn(ds * us, 1.5e-5f)))
            / (0.069f * ds * fmaxf(us, 0.2f));
        const float fs = melt(
            df,
            S > 0.0f,
            l,
            cs
        );

        float f0 = __shfl_up_sync(mask, fs, 1);
        if (l == 0) f0 = carry_in;
        const float fg = melt(
            heat
            * (2.0f + 0.6f * sqrtf(__fdiv_rn(dg * ug, 1.5e-5f)))
            / (0.52359878f * g * sq(dg) * fmaxf(ug, 0.2f)),
            G.N > 0.0f,
            l,
            cg
        );

        /*
         * All lanes participate in both scans, including padding.
         */
        if (k < 0) {
            continue;
        }

        /*
         * Stage 2: reduced mixed-phase polarimetric closure.
         */
        const float dry = 0.176f / 0.93f;

        const float bs =
            4.0f * fs * (1.0f - fs);

        const float bg =
            4.0f * fg * (1.0f - fg);

        S *= dry + (0.81f - dry) * fs + 0.75f * bs;

        float U =
            G.Z * sq(__fdiv_rn(dens[b], 900.0f))
            * (dry + (0.81f - dry) * fg + 0.38f * bg)
            / (
                1.0f
                + sq(sq(7.0f * G.scale / (0.19f * wave)))
            );

        const float b_eff = (mode != 0) ? clip(blend) : 0.0f;
        const float raw = R.Z + S + U;
        const float dr = clip(
            (3.672f * R.scale - 0.35f) * 1.35f,
            0.0f,
            4.5f
        );
        const float zv_leg =
            R.Z * expf(-0.23025851f * dr)
            + S * expf(
                -0.23025851f * (0.15f + 2.0f * bs)
            )
            + U * expf(
                -0.23025851f * (0.1f + 0.65f * bg)
            );
        const float zh_leg =
            raw <= 3.16227766e-4f
            ? -35.0f
            : fmaxf(-35.0f, 10.0f * log10f(raw));
        const float vv_leg =
            zv_leg <= 3.16227766e-4f
            ? -35.0f
            : fmaxf(-35.0f, 10.0f * log10f(zv_leg));

        float bs_pol = bs;
        if (b_eff > 0.0f && mode == 2 && env > 0.0f && S > 0.0f && raw < 3000.0f) {
            const float a = env * (1.0f - tempo_pol::rise(fabsf(w), 2.0f, 6.0f));
            if (df > 0.0f && fs > f0) {
                const float h_m = fs - f0;
                const float p_m = 0.5f * a * clip(h_m / df);
                const float x1 = f0 + 0.211324865f * h_m;
                const float x2 = f0 + 0.788675135f * h_m;
                const float d1 = tempo_pol::snow_add(S, raw, r, qs, READ(qc), qr, qg, t, x1, p_m);
                const float d2 = tempo_pol::snow_add(S, raw, r, qs, READ(qc), qr, qg, t, x2, p_m);
                if (d1 + d2 > 0.0f) {
                    bs_pol = clip((S * bs + 4.0f * (d1 * x1 * (1.0f - x1) + d2 * x2 * (1.0f - x2)))
                                  / (S + d1 + d2));
                    S += d1 + d2;
                }
            } else {
                S += tempo_pol::snow_add(S, raw, r, qs, READ(qc), qr, qg, t, fs, a);
            }
        }
        if (b_eff > 0.0f && raw > 1.0e5f) {
            const float k2 = 0.8f * sq(3.14159274f * 7.0f / wave)
                           * sq(1.0f - 1.0e5f / raw);
            R.Z /= 1.0f + k2 * sq(R.scale);
            U   /= 1.0f + k2 * sq(G.scale);
        }
        const float Z = R.Z + S + U;
        const float gain = (b_eff > 0.0f) ? tempo_pol::core_gain(Z) : 1.0f;

        const float inv =
            Z > 0.0f ? 1.0f / Z : 0.0f;

        const float zv_fix =
            R.Z * expf(-0.23025851f * dr)
            + S * expf(
                -0.23025851f * (0.15f + 2.0f * bs_pol)
            )
            + U * expf(
                -0.23025851f * (0.1f + 0.65f * bg)
            );

        const float zh_fix =
            Z * gain <= 3.16227766e-4f
            ? -35.0f
            : fmaxf(-35.0f, 10.0f * log10f(Z * gain));
        const float vv_fix =
            zv_fix * gain <= 3.16227766e-4f
            ? -35.0f
            : fmaxf(-35.0f, 10.0f * log10f(zv_fix * gain));

        float zh = zh_leg;
        float vv = vv_leg;
        if (b_eff >= 1.0f) {
            zh = zh_fix;
            vv = vv_fix;
        } else if (b_eff > 0.0f) {
            const float zh_l = (zh_fix > -30.0f && zh_leg <= -30.0f) ? -30.0f : zh_leg;
            const float vv_l = (vv_fix > -30.0f && vv_leg <= -30.0f) ? -30.0f : vv_leg;
            zh = (zh_fix <= -35.0f && zh_leg <= -35.0f) ? -35.0f : fmaxf(-35.0f, (1.0f - b_eff) * zh_l + b_eff * zh_fix);
            vv = (vv_fix <= -35.0f && vv_leg <= -35.0f) ? -35.0f : fmaxf(-35.0f, (1.0f - b_eff) * vv_l + b_eff * vv_fix);
        }
        // Preserve exact legacy high-Z input for SHI/MESH/POSH/GLM (bitwise invariant across blend).
        const float hail_zh = zh_leg;

        /*
         * Stage 3: radar-weighted Doppler velocity.
         */
        const float vt =
            (R.Z * ur + S * us + U * ug) * inv;

        const float h = z - j.radar_alt_m;

        j.fs[i] = fs;
        j.fg[i] = fg;

        j.zh[i] = fmaxf(-35.0f, zh);
        j.zv[i] = fmaxf(-35.0f, vv);

        j.zdr[i] =
            fmaxf(-35.0f, zh) - fmaxf(-35.0f, vv);

        j.kdp[i] =
            (107.0f / wave) * 1000.0f * r
            * (
                0.52f * qr * dr
                + 0.3f * qs * bs
                + 0.15f * qg * bg
            );

        j.cc[i] = clip(
            1.0f
            - inv * (
                0.006f * R.Z
                + S * (0.01f + 0.13f * bs_pol)
                + U * (0.06f + 0.07f * bg)
            )
        );

        j.ldr[i] = 10.0f * log10f(
            fmaxf(
                0.0001f,
                inv * (
                    0.0004f * R.Z
                    + S * (0.002f + 0.02f * bs_pol)
                    + U * 0.025f
                )
            )
        );

        j.vt[i] = vt;

        j.vr[i] =
            (
                X * READ(u)
                + Y * READ(v)
                + h * (w - vt)
            )
            / sqrtf(
                fmaxf(1.0f, X * X + Y * Y + h * h)
            );

        /*
         * Stage 4: column hail diagnostics.
         */
        if (k == 0) {
            ground = z - 0.5f * dz;
        }

        if (t >= 0.0f) {
            h0 = fmaxf(h0, z + 0.5f * dz);
        }

        H +=
            0.1f * dz * 5.0e-6f
            * expf(0.084f * 2.302585093f * hail_zh)
            * clip((hail_zh - 40.0f) * 0.1f)
            * clip(-t * 0.05f);

        /*
         * Exponential number-distribution 99.95th percentile.
         * -log(0.0005) = 7.60090246...
         */
        if (qg >= 1.0e-6f && g >= 400.0f) {
            M = fmaxf(M, 7.60090246f * G.scale);
        }

        /*
         * Stage 5: mixed-phase updraft and graupel-flux proxy.
         * FED is locally area-normalized. Spatial spreading
         * requires the separate T07 neighborhood operator.
         */
        if (
            w > 5.0f
            && qg > 0.0005f
            && t <= -10.0f
            && t >= -30.0f
        ) {
            const float vol = A * dz * 0.001f;

            V += vol;

            const float mixed =
                clip((qs + READ(qi)) * 2000.0f)
                * clip(READ(qc) * 2000.0f);

            F +=
                vol
                * clip(1.0f - __fdiv_rn(fabsf(t + 15.0f), 10.0f))
                * mixed * r * w * qg;
        }
    }

    ground = reduce(ground);
    H = reduce(H);
    M = reduce<true>(M);
    F = reduce(F);
    V = reduce(V);
    h0 = reduce<true>(h0);

    if (l == 0) {
        const float agl = fmaxf(0.0f, h0 - ground);

        const float wt =
            fmaxf(20.0f, 0.0575f * agl - 121.0f);

        j.shi[c] = H;
        j.mesh[c] = 2.54f * sqrtf(H);
        j.dmax[c] = M;

        j.posh[c] = clip(
            50.0f
            + 29.0f * logf(fmaxf(1.0e-20f, H / wt)),
            0.0f,
            100.0f
        );

        j.flash[c] = F;
        j.fed[c] = F * 64.0f / A;
        j.volume[c] = V;
    }
}

#undef READ

extern "C" __global__ void tempo_columns(TempoJob j)
{
    tempo_columns_impl(j, 0, 0.0f);
}

extern "C" __global__ void tempo_columns_s(TempoJob j, int mode)
{
    tempo_columns_impl(j, mode, 1.0f);
}

extern "C" __global__ void tempo_columns_sb(TempoJob j, int mode, float blend)
{
    tempo_columns_impl(j, mode, blend);
}



extern "C" __global__ void tempo_columns_sb_flat(
    int nc, int nz, int band, float radar_alt_m, int mode, float blend,
    const float *T, const float *pressure, const float *rho,
    const float *z, const float *dz,
    const float *qv, const float *qc, const float *qr, const float *nr,
    const float *qs, const float *qi, const float *qg, const float *ng, const float *volg,
    const float *u, const float *v, const float *w,
    const float *x, const float *y, const float *area,
    float *fs, float *fg, float *zh, float *zv,
    float *zdr, float *kdp, float *cc, float *ldr,
    float *vt, float *vr,
    float *shi, float *mesh, float *posh, float *dmax,
    float *flash, float *fed, float *volume
) {
    TempoJob j;
    j.nc = nc; j.nz = nz; j.band = band; j.radar_alt_m = radar_alt_m;
    j.T = T; j.pressure = pressure; j.rho = rho; j.z = z; j.dz = dz;
    j.qv = qv; j.qc = qc; j.qr = qr; j.nr = nr; j.qs = qs; j.qi = qi;
    j.qg = qg; j.ng = ng; j.volg = volg; j.u = u; j.v = v; j.w = w;
    j.x = x; j.y = y; j.area = area;
    j.fs = fs; j.fg = fg; j.zh = zh; j.zv = zv; j.zdr = zdr; j.kdp = kdp;
    j.cc = cc; j.ldr = ldr; j.vt = vt; j.vr = vr;
    j.shi = shi; j.mesh = mesh; j.posh = posh; j.dmax = dmax;
    j.flash = flash; j.fed = fed; j.volume = volume;
    const float b = fminf(1.0f, fmaxf(0.0f, blend));
    if (mode == 0 || b <= 0.0f) {
        tempo_columns_impl(j, 0, 0.0f);
    } else {
        tempo_columns_impl(j, mode, b);
    }
}
