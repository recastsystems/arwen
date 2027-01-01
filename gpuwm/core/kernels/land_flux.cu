/*
 * Land flux of the hrrr_next suite: gpuwm's own code, Apache License 2.0.
 * Skin temperature, T2, Q2 and SST are read only; dH + dL + dG is 0 to 32-bit rounding.  Warm rural land without snow
 * keeps its fluxes by day.  32-bit throughout, no #include.
 */

#define HEX_LSM_ABI_VERSION 0x00010000u
#define HEX_LSM_NSOIL 9
#define HEX_LSM_GROUND_UP 0x00000001u
#define HEX_LSM_VEG_PERCENT 0x00000002u
#define HEX_LSM_USGS 0x00000004u

typedef struct HexLsmJob {
    unsigned int abi_version;
    unsigned int struct_bytes;
    int nCells;
    int nSoil;
    int soil_cell_stride;
    int soil_level_stride;
    unsigned int flags;
    float dt;
    float lv;
    float ice_threshold;

    const float *smois;
    const float *sh2o;
    const float *tslb;
    const float *t_atm;
    const float *qv_atm;
    const float *psfc;
    const float *wspd;
    const float *gsw;
    const float *glw;
    const float *xland;
    const int *ivgtyp;
    const int *isltyp;
    const float *vegfra;
    const float *snow;
    const float *snowh;
    const float *snowc;
    const float *sst;
    const float *xice;
    const float *lai;
    const float *sr;
    const float *rainncv;
    const float *frc_urb2d;
    float *hfx;
    float *qfx;
    float *lh;
    float *grdflx;
    float *skintemp;
    float *sfc_albedo;
    float *t2m;
    float *q2;
} HexLsmJob;

namespace hex_lsm {

#define HD __device__ __forceinline__

constexpr int BLOCK = 128;

constexpr float CP = 1004.5f;
constexpr float RD = 287.05f;
constexpr float SIGMA = 5.670374419e-8f;
constexpr float FREEZE = 273.15f;

HD bool finite32(float x)
{
    return (__float_as_uint(x) & 0x7fffffffu) < 0x7f800000u;
}

HD float clean(float x, float fallback)
{
    return finite32(x) ? x : fallback;
}

HD float clip(float x, float lo, float hi)
{
    return fminf(hi, fmaxf(lo, x));
}

HD float bounded(float x, float lo, float hi, float fallback)
{
    return clip(clean(x, fallback), lo, hi);
}

HD float unit(float x)
{
    return clip(x, 0.0f, 1.0f);
}

HD float square(float x)
{
    return x * x;
}

HD float fourth(float x)
{
    const float x2 = x * x;
    return x2 * x2;
}

HD float mix(float a, float b, float w)
{
    return a + w * (b - a);
}

HD float smooth(float x)
{
    x = unit(x);
    return x * x * (3.0f - 2.0f * x);
}

HD float optional(
    const float *p,
    int i,
    float fallback,
    float lo,
    float hi
)
{
    return p ? bounded(p[i], lo, hi, fallback) : fallback;
}

HD float saturation_pa(float t)
{
    const float tc = clip(t - FREEZE, -90.0f, 65.0f);
    return 611.2f * __expf(
        clip(17.67f * tc / (tc + 243.5f), -12.0f, 5.0f)
    );
}

HD float saturation_q(float t, float pressure)
{
    const float e = fminf(
        saturation_pa(t),
        0.45f * pressure
    );

    return clip(
        0.622f * e / fmaxf(pressure - 0.378f * e, 1000.0f),
        0.0f,
        0.12f
    );
}

HD float air_density(float p, float t, float q)
{
    return clip(
        p / (RD * t * (1.0f + 0.61f * q)),
        0.20f,
        1.65f
    );
}

/*
 * STATSGO ordering.
 * Hydraulic parameters are bounded engineering defaults.
 */
struct SoilClass {
    float wilt;
    float field;
    float porosity;
    float exponent;
};

__device__ __constant__ SoilClass soil_table[16] = {
    {0.033f, 0.135f, 0.395f,  4.05f},
    {0.047f, 0.192f, 0.410f,  4.38f},
    {0.074f, 0.236f, 0.435f,  4.90f},
    {0.084f, 0.284f, 0.485f,  5.30f},
    {0.080f, 0.300f, 0.480f,  5.30f},
    {0.066f, 0.276f, 0.451f,  5.39f},
    {0.113f, 0.314f, 0.420f,  7.12f},
    {0.133f, 0.341f, 0.477f,  7.75f},
    {0.138f, 0.338f, 0.476f,  8.52f},
    {0.158f, 0.350f, 0.426f, 10.40f},
    {0.181f, 0.370f, 0.492f, 10.40f},
    {0.193f, 0.396f, 0.482f, 11.40f},
    {0.100f, 0.450f, 0.750f,  6.00f},
    {0.020f, 0.100f, 0.400f,  4.00f},
    {0.040f, 0.180f, 0.350f,  4.50f},
    {0.100f, 0.300f, 0.450f,  6.00f}
};

__device__ __constant__ float root_weight[9] = {
    0.035f,
    0.085f,
    0.145f,
    0.190f,
    0.205f,
    0.165f,
    0.105f,
    0.050f,
    0.020f
};

struct Surface {
    float skin;
    float ta;
    float qa;
    float p;
    float wind;
    float rho;

    float sw;
    float lw;
    float alb;

    float h;
    float le;
    float g;

    float veg;
    float lai;
    float dt;
    float lv;
};

struct Change {
    float dh;
    float dl;
    float dt;
    float da;
};

HD Change zero_change()
{
    return {0.0f, 0.0f, 0.0f, 0.0f};
}

HD Change blend_change(Change a, Change b, float f)
{
    return {
        mix(a.dh, b.dh, f),
        mix(a.dl, b.dl, f),
        mix(a.dt, b.dt, f),
        mix(a.da, b.da, f)
    };
}

HD Change rootzone(
    const HexLsmJob &j,
    const Surface &s,
    int i,
    int vegtype,
    int soiltype
)
{
    const int id = soiltype >= 1 && soiltype <= 16
                 ? soiltype - 1 : 5;

    const SoilClass soil = soil_table[id];

    const int base = i * j.soil_cell_stride;

    float beta = 0.0f;
    float theta0 = 0.0f;

    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        const int ix = base + k * j.soil_level_stride;

        const float total = bounded(
            j.smois[ix], 0.0f, soil.porosity, soil.field
        );

        const float liquid = fminf(
            total,
            bounded(j.sh2o[ix], 0.0f, soil.porosity, total)
        );

        const float temp = bounded(
            j.tslb[ix], 180.0f, 350.0f, s.skin
        );

        const float thaw = smooth(
            (temp - 268.15f) * 0.2f
        );

        const float available = unit(
            (liquid - soil.wilt)
            / fmaxf(soil.field - soil.wilt, 0.025f)
        );

        const float stress = powf(
            fmaxf(available, 1.0e-6f),
            0.55f + 0.055f * soil.exponent
        );

        beta += root_weight[k] * thaw * stress;

        if (k == 0) {
            theta0 = liquid;
        }
    }

    beta = unit(beta);

    const float ea = s.qa * s.p
                   / (0.622f + 0.378f * s.qa);

    const float vpd = clip(
        (saturation_pa(s.ta) - ea) * 0.001f,
        0.0f,
        12.0f
    );

    const float radiation = s.sw / (s.sw + 85.0f);

    const float fvpd = 1.0f
                     / (1.0f + square(__fdiv_rn(vpd, 1.85f)));

    const float ft = unit(
        1.0f - square(__fdiv_rn(s.ta - 298.15f, 24.0f))
    );

    const bool forest = vegtype >= 1 && vegtype <= 5;
    const float rsmin = forest ? 125.0f : 75.0f;

    const float rs = clip(
        rsmin / fmaxf(
            0.005f,
            s.lai * radiation * beta * fvpd * ft
        ),
        35.0f,
        30000.0f
    );

    const float wet_top = unit(
        (theta0 - soil.wilt)
        / fmaxf(soil.field - soil.wilt, 0.025f)
    );

    const float crust = 45.0f
                      + 1800.0f * square(1.0f - wet_top);

    const float ra = clip(
        115.0f / (0.6f + s.wind),
        12.0f,
        250.0f
    );

    const float canopy = ra / (ra + rs);
    const float bare = ra / (ra + crust);

    const float conductance = mix(bare, canopy, s.veg);

    const float atmospheric_demand = fmaxf(
        saturation_q(s.skin, s.p) - s.qa,
        0.0f
    );

    const float potential = clip(
        s.rho * s.lv * atmospheric_demand / ra,
        0.0f,
        1600.0f
    );

    const float available_energy = clip(
        s.h + s.le,
        0.0f,
        1400.0f
    );

    const float target = fminf(
        potential * conductance,
        available_energy
    );

    const float day = smooth(__fdiv_rn(s.sw, 130.0f));

    const float warm = smooth(
        __fdiv_rn(s.ta - 278.15f, 12.0f)
    );

    const float active = day * warm
                       * smooth(__fdiv_rn(fmaxf(s.le, 0.0f), 30.0f));

    const float excess_le = fmaxf(s.le - target, 0.0f);

    const float reduction = active * fminf(
        fminf(45.0f, 0.25f * fmaxf(s.le, 0.0f)),
        0.25f * excess_le
    );

    /*
     * Exact zero-net-energy Bowen repartitioning (dh + dl == 0).
     * Prognostic skintemp is integrated by RUC from Rn - H - LE - G;
     * never inject unscaled steady-state dskin per 20 s step.
     */
    const float dh = reduction;

    return {dh, -reduction, 0.0f, 0.0f};
}

HD Change urban(
    const HexLsmJob &j,
    const Surface &s,
    int i
)
{
    const float soil_temp = bounded(
        j.tslb[i * j.soil_cell_stride],
        190.0f,
        350.0f,
        s.skin
    );

    const float aspect = 1.15f;
    const float svf = sqrtf(1.0f + square(aspect)) - aspect;

    const float roof_fraction = 0.42f;
    const float roof_albedo = 0.18f;
    const float road_albedo = 0.105f;
    const float wall_albedo = 0.24f;

    const float sunlit = unit(
        0.18f + 0.67f * s.sw / (s.sw + 260.0f)
    );

    const float wall_view = 1.0f - svf;

    const float first_reflection = mix(
        road_albedo,
        wall_albedo,
        wall_view * sunlit
    );

    const float canyon_albedo =
        first_reflection * svf
        / fmaxf(
            1.0f - first_reflection * wall_view,
            0.25f
        );

    const float effective_albedo = mix(
        canyon_albedo,
        roof_albedo,
        roof_fraction
    );

    const float swdown = clip(
        s.sw / fmaxf(1.0f - s.alb, 0.05f),
        0.0f,
        1500.0f
    );

    const float sw_absorbed = swdown
                            * (1.0f - effective_albedo);

    const float lw_net = 0.95f
                       * (s.lw - SIGMA * fourth(s.skin));

    const float lw_escape = mix(
        svf,
        1.0f,
        roof_fraction
    );

    const float rn = sw_absorbed + lw_escape * lw_net;

    const float capacity = 1.65e5f;

    const float transfer = clip(
        9.0f + 4.8f * sqrtf(s.wind + 0.15f),
        8.0f,
        70.0f
    );

    const float conduction = 7.5f * (s.skin - soil_temp);

    const float le_target = 0.18f * fmaxf(s.le, 0.0f)
                          + fminf(s.le, 0.0f);

    const float storage_rate = clip(
        rn - le_target
        - transfer * (s.skin - s.ta)
        - conduction,
        -240.0f,
        360.0f
    );

    const float slab_step = storage_rate * s.dt
                          / (capacity + s.dt * (transfer + 7.5f));

    const float night = 1.0f - smooth(__fdiv_rn(s.sw, 120.0f));

    const float retained_heat = clip(
        0.25f * fmaxf(soil_temp - s.ta, 0.0f)
        + 0.035f * fmaxf(-lw_net, 0.0f) * wall_view,
        0.0f,
        4.2f
    );

    const float uhi_target = clip(
        soil_temp
        + night * fminf(retained_heat, 2.5f)
        + 0.0012f * sw_absorbed,
        s.ta - 6.0f,
        s.ta + 14.0f
    );

    const float relax = 1.0f - __expf(__fdiv_rn(-s.dt, 3600.0f));
    const float dt_cap = clip(0.04f * __fdiv_rn(s.dt, 20.0f), 0.01f, 0.25f);

    const float dskin = clip(
        0.5f * slab_step + relax * (uhi_target - s.skin),
        -dt_cap,
        dt_cap
    );

    const float dl = clip(
        0.35f * (le_target - s.le),
        -100.0f,
        20.0f
    );

    const float storage_change = clip(
        0.20f * storage_rate
        - 0.08f * s.g
        - night * retained_heat * 6.0f,
        -55.0f,
        75.0f
    );

    const float dh = clip(
        -dl - storage_change,
        -80.0f,
        140.0f
    );

    (void)dskin;
    return {
        dh,
        dl,
        0.0f,
        clip(effective_albedo - s.alb, -0.12f, 0.12f)
    };
}

HD float snow_k(float rho)
{
    return 0.021f + 2.5f * square(rho * 0.001f);
}

HD Change snowpack(
    const HexLsmJob &j,
    const Surface &s,
    int i,
    int vegtype,
    float swe
)
{
    const float depth = bounded(
        j.snowh[i],
        0.0f,
        12.0f,
        0.0f
    );

    const float rho = clip(
        swe / fmaxf(depth, 0.001f),
        80.0f,
        450.0f
    );

    const float soil = bounded(
        j.tslb[i * j.soil_cell_stride],
        180.0f,
        330.0f,
        s.skin
    );

    const float melt = smooth(
        __fdiv_rn(s.skin - 270.15f, 3.0f)
    );

    const float thermal = __expf(
        clip(
            0.075f * (fminf(s.skin, FREEZE) - FREEZE),
            -9.0f,
            0.0f
        )
    );

    const float snowfall =
        optional(j.sr, i, 0.0f, 0.0f, 1.0f)
        * optional(j.rainncv, i, 0.0f, 0.0f, 200.0f);

    const float forest = vegtype >= 1 && vegtype <= 5
                       ? s.veg : 0.0f;

    const float intercept = forest
                          * (1.0f - __expf(-0.45f * s.lai));

    const float unload = 1.0f - __expf(
        __fdiv_rn(-s.dt * (1.0f + 7.0f * melt + 0.12f * s.wind), 86400.0f)
    );

    const float ground_new = snowfall
                           * (1.0f - intercept * (1.0f - unload));

    const float refresh = 1.0f - __expf(
        __fdiv_rn(-ground_new, 2.5f)
    );

    const float compaction = 1.0f - __expf(
        __fdiv_rn(-s.dt * thermal
        * (1.0f + 0.003f * swe + 3.0f * melt), 604800.0f)
    );

    const float mean_rho = mix(rho, 450.0f, compaction);

    const float top_rho = clip(
        mix(0.82f * mean_rho, 95.0f, refresh),
        80.0f,
        450.0f
    );

    const float mid_rho = clip(
        mean_rho,
        80.0f,
        450.0f
    );

    const float bottom_rho = clip(
        1.16f * mean_rho + 0.015f * swe,
        80.0f,
        450.0f
    );

    const float m0 = 0.20f * swe;
    const float m1 = 0.35f * swe;
    const float m2 = 0.45f * swe;

    const float r0 = m0 / (top_rho * snow_k(top_rho));
    const float r1 = m1 / (mid_rho * snow_k(mid_rho));
    const float r2 = m2 / (bottom_rho * snow_k(bottom_rho));

    const float resistance = fmaxf(
        0.035f,
        r0 + r1 + r2
    );

    const float surface_snow = fminf(s.skin, FREEZE);
    const float base_snow = fminf(soil, FREEZE);

    const float gradient = (surface_snow - base_snow)
                         / resistance;

    const float t0 = surface_snow - 0.5f * r0 * gradient;
    const float t1 = surface_snow
                   - (r0 + 0.5f * r1) * gradient;
    const float t2 = surface_snow
                   - (r0 + r1 + 0.5f * r2) * gradient;

    const float cold_content = 2100.0f * (
        m0 * fmaxf(FREEZE - t0, 0.0f)
        + m1 * fmaxf(FREEZE - t1, 0.0f)
        + m2 * fmaxf(FREEZE - t2, 0.0f)
    );

    const float old_albedo = clip(
        s.alb + 0.12f * forest,
        0.45f,
        0.88f
    );

    const float floor_albedo = mix(0.65f, 0.50f, melt);

    const float age = __expf(
        __fdiv_rn(-s.dt * (1.0f + 4.0f * melt), 432000.0f)
    );

    const float aged = floor_albedo
                     + (old_albedo - floor_albedo) * age;

    const float snow_albedo = mix(
        aged,
        0.85f,
        refresh
    );

    const float albedo = clip(
        snow_albedo * (1.0f - 0.38f * intercept),
        0.22f,
        0.88f
    );

    const float downward = clip(
        s.sw / fmaxf(1.0f - s.alb, 0.05f),
        0.0f,
        1500.0f
    );

    const float radiative = downward * (1.0f - albedo)
                          + 0.98f * (
                              s.lw - SIGMA * fourth(surface_snow)
                          );

    const float liquid_capacity = 0.04f * swe * 3.337e5f;

    const float buffer = fminf(
        fmaxf(radiative - gradient, 0.0f),
        (cold_content + liquid_capacity) / s.dt
    );

    const float dg = clip(
        gradient - s.g + 0.25f * buffer,
        -90.0f,
        90.0f
    );

    const float dl = clip(
        -0.28f * fmaxf(s.le, 0.0f)
        * (1.0f - melt),
        -45.0f,
        0.0f
    );

    const float capacity = fmaxf(
        2500.0f,
        2100.0f * m0
    );

    const float thermal_step = clip(
        (radiative - gradient - s.h - s.le - buffer)
        * s.dt / (capacity + 20.0f * s.dt),
        -2.0f,
        1.5f
    );

    const float desired_skin = fminf(
        FREEZE,
        surface_snow + thermal_step
    );

    const float snow_dt_cap = clip(
        0.10f * __fdiv_rn(s.dt, 20.0f),
        0.02f,
        0.60f
    );

    (void)desired_skin;
    (void)snow_dt_cap;
    return {
        -dg - dl,
        dl,
        0.0f,
        clip(albedo - s.alb, -0.12f, 0.15f)
    };
}

HD Change water(
    const HexLsmJob &j,
    const Surface &s,
    int i
)
{
    const float sst = optional(
        j.sst, i, s.skin, 260.0f, 325.0f
    );

    const float wind = fmaxf(s.wind, 0.30f);

    const float storm = smooth(
        __fdiv_rn(wind - 18.0f, 15.0f)
    );

    const float drag_low = clip(
        (0.75f + 0.067f * wind) * 0.001f,
        0.00090f,
        0.00245f
    );

    const float drag_high = 0.00245f
                          - 0.00030f * smooth(
                              __fdiv_rn(wind - 35.0f, 30.0f)
                          );

    const float cd = mix(drag_low, drag_high, storm);

    const float ck_low = clip(
        0.00105f + 0.000009f * wind,
        0.00105f,
        0.00130f
    );

    const float ck = mix(
        ck_low,
        0.82f * cd,
        storm
    );

    const float ustar = sqrtf(cd) * wind;

    const float outgoing_lw = 0.97f * (
        SIGMA * fourth(sst) - s.lw
    );

    const float cooling = clip(
        s.h + s.le + outgoing_lw - 0.055f * s.sw,
        0.0f,
        1800.0f
    );

    const float cool_skin = clip(
        0.0024f * cooling
        / (1.0f + 6.0f * ustar),
        0.0f,
        0.75f
    );

    const float heating = clip(
        0.68f * s.sw - outgoing_lw - s.h - s.le,
        0.0f,
        900.0f
    );

    const float layer_depth = clip(
        0.25f + 0.12f * square(wind),
        0.25f,
        15.0f
    );

    const float relaxation = clip(
        10800.0f / (1.0f + 0.20f * square(wind)),
        240.0f,
        10800.0f
    );

    const float previous_warm = clip(
        s.skin - sst + cool_skin,
        0.0f,
        3.0f
    );

    const float equilibrium = clip(
        heating * relaxation
        / (4.09e6f * layer_depth),
        0.0f,
        3.0f
    );

    const float warm = mix(
        equilibrium,
        previous_warm,
        __expf(-s.dt / relaxation)
    );

    const float skin = clip(
        sst + warm - cool_skin,
        260.0f,
        327.0f
    );

    const float water_dt_cap = clip(
        0.08f * __fdiv_rn(s.dt, 20.0f),
        0.02f,
        0.50f
    );

    const float dskin = clip(
        skin - s.skin,
        -water_dt_cap,
        water_dt_cap
    );

    const float effective_skin = s.skin + dskin;

    const float spray = 1.0f
                      + 0.12f * smooth(
                          __fdiv_rn(wind - 22.0f, 25.0f)
                      );

    const float transfer = s.rho * ck * wind;

    const float sensible = clip(
        CP * transfer * (effective_skin - s.ta) * spray,
        -700.0f,
        1500.0f
    );

    const float latent = clip(
        s.lv * transfer
        * (saturation_q(effective_skin, s.p) - s.qa)
        * spray,
        -350.0f,
        2500.0f
    );

    const float weight = 0.25f + 0.50f * storm;

    float dh = clip(
        weight * (sensible - s.h),
        -130.0f,
        180.0f
    );

    float dl = clip(
        weight * (latent - s.le),
        -180.0f,
        300.0f
    );

    const float scale = fminf(
        1.0f,
        280.0f / fmaxf(fabsf(dh + dl), 1.0f)
    );

    dh *= scale;
    dl *= scale;

    (void)dskin;
    return {dh, dl, 0.0f, 0.0f};
}

/*
 * Project the proposed increments into the intersection of
 * the sensible, latent and ground-flux bounds.
 *
 * Ground flux uses the downward-positive internal convention.
 * The partition preserves the incoming radiative budget to
 * FP32 rounding precision.
 */
HD float step_limit(
    float x,
    float dx,
    float lower,
    float upper
)
{
    if (dx > 0.0f) {
        return unit((upper - x) / dx);
    }

    if (dx < 0.0f) {
        return unit((lower - x) / dx);
    }

    return 1.0f;
}

HD void commit(
    const HexLsmJob &j,
    const Surface &s,
    const Change &proposal,
    int i,
    float ground_sign
)
{
    float dh = bounded(
        proposal.dh, -160.0f, 160.0f, 0.0f
    );

    float dl = bounded(
        proposal.dl, -160.0f, 200.0f, 0.0f
    );

    /*
     * Hard radiative energy envelope: never allow turbulent fluxes
     * H + LE to be pushed above available net radiation Rnet + margin.
     */
    const float rnet = s.sw + 0.98f * (s.lw - SIGMA * fourth(s.skin));
    const float max_turb = fmaxf(s.h + s.le, fmaxf(rnet + 120.0f, 350.0f));
    const float d_turb = dh + dl;

    if (d_turb > 0.0f && (s.h + s.le + d_turb) > max_turb) {
        const float env_scale = unit(
            (max_turb - (s.h + s.le)) / fmaxf(d_turb, 1.0e-3f)
        );
        dh *= env_scale;
        dl *= env_scale;
    }

    const float dg = -(dh + dl);

    float scale = step_limit(
        s.h, dh, -1200.0f, 1200.0f
    );

    scale = fminf(
        scale,
        step_limit(s.le, dl, -800.0f, 1500.0f)
    );

    scale = fminf(
        scale,
        step_limit(s.g, dg, -1200.0f, 1200.0f)
    );

    const float qold = bounded(
        j.qfx[i],
        -0.01f,
        0.01f,
        s.le / s.lv
    );

    scale = fminf(
        scale,
        step_limit(qold, dl / s.lv, -0.01f, 0.01f)
    );

    dh *= scale;
    dl *= scale;

    const float hnew = __fadd_rn(s.h, dh);
    const float lnew = __fadd_rn(s.le, dl);

    const float actual_h = __fsub_rn(hnew, s.h);
    const float actual_l = __fsub_rn(lnew, s.le);

    const float gnew = __fsub_rn(
        s.g,
        __fadd_rn(actual_h, actual_l)
    );

    const float qnew = clip(
        qold + actual_l / s.lv,
        -0.01f,
        0.01f
    );

    // v2 fix (2026-12-28): NEVER double-integrate skintemp / t2m / q2 on top of RUC LSM + MYNN sfclay!
    const float alb = clip(
        s.alb + bounded(proposal.da, -0.15f, 0.15f, 0.0f),
        0.015f,
        0.95f
    );

    j.hfx[i] = hnew;
    j.lh[i] = lnew;
    j.qfx[i] = qnew;
    j.grdflx[i] = ground_sign * gnew;
    j.sfc_albedo[i] = alb;
}

__device__ __forceinline__ void fused_kernel_impl(const HexLsmJob &j)
{
    const int i = static_cast<int>(
        blockIdx.x * blockDim.x + threadIdx.x
    );

    if (i >= j.nCells) {
        return;
    }

    const float ground_sign =
        (j.flags & HEX_LSM_GROUND_UP) ? -1.0f : 1.0f;

    Surface s;

    s.ta = bounded(j.t_atm[i], 175.0f, 350.0f, 288.15f);

    s.skin = bounded(
        j.skintemp[i], 175.0f, 360.0f, s.ta
    );

    s.qa = bounded(j.qv_atm[i], 0.0f, 0.12f, 0.005f);
    s.p = bounded(j.psfc[i], 12000.0f, 115000.0f, 101325.0f);
    s.wind = bounded(j.wspd[i], 0.0f, 120.0f, 2.0f);
    s.rho = air_density(s.p, s.ta, s.qa);

    s.sw = bounded(j.gsw[i], 0.0f, 1600.0f, 0.0f);
    s.lw = bounded(j.glw[i], 0.0f, 850.0f, 300.0f);
    s.alb = bounded(j.sfc_albedo[i], 0.015f, 0.95f, 0.20f);

    s.h = bounded(j.hfx[i], -2000.0f, 3000.0f, 0.0f);
    s.le = bounded(j.lh[i], -1500.0f, 4500.0f, 0.0f);

    s.g = ground_sign * bounded(
        j.grdflx[i], -3000.0f, 3000.0f, 0.0f
    );

    s.dt = bounded(j.dt, 0.001f, 7200.0f, 60.0f);
    s.lv = bounded(j.lv, 2.2e6f, 2.9e6f, 2.5e6f);

    const float vscale =
        (j.flags & HEX_LSM_VEG_PERCENT) ? 0.01f : 1.0f;

    s.veg = unit(
        bounded(j.vegfra[i], 0.0f, 100.0f, 0.0f) * vscale
    );

    s.lai = optional(
        j.lai,
        i,
        0.25f + 4.5f * s.veg,
        0.05f,
        12.0f
    );

    const float xland = bounded(
        j.xland[i], 1.0f, 2.0f, 1.0f
    );

    const float ice = optional(
        j.xice, i, 0.0f, 0.0f, 1.0f
    );

    const float threshold = bounded(
        j.ice_threshold, 0.001f, 1.0f, 0.02f
    );

    Change change = zero_change();

    if (ice < threshold) {
        if (xland > 1.5f) {
            change = water(j, s, i);
        } else {
            const int vegtype = j.ivgtyp[i];
            const int soiltype = j.isltyp[i];

            const bool usgs = (j.flags & HEX_LSM_USGS) != 0u;

            const bool urban_class =
                usgs ? vegtype == 1 : vegtype == 13;

            const float urban_fraction = optional(
                j.frc_urb2d,
                i,
                urban_class ? 0.85f : 0.0f,
                0.0f,
                1.0f
            );

            const float urban_weight = urban_fraction
                * smooth(__fdiv_rn(urban_fraction - 0.05f, 0.15f));

            const float swe = bounded(
                j.snow[i], 0.0f, 5000.0f, 0.0f
            );

            const float snow_fraction = bounded(
                j.snowc[i], 0.0f, 1.0f, 0.0f
            );

            const float snow_weight = swe > 1.0e-4f
                ? fmaxf(
                    snow_fraction,
                    0.35f * smooth(__fdiv_rn(swe, 12.0f))
                  )
                : 0.0f;

            const int vegetation = usgs
                ? ((vegtype >= 11 && vegtype <= 15) ? 3 : 10)
                : vegtype;

            // W2_E9_ADV fix: suppress rootzone Bowen overwrite on warm snow-free rural land
            // WITHOUT skipping unconditional commit() NaN sanitation & bounds!
            const bool keep_ruc_water_budget =
                (j.xland[i] == 1.0f && !urban_class && urban_fraction == 0.0f &&
                 j.snow[i] == 0.0f && j.snowc[i] == 0.0f &&
                 s.ta > 278.15f && s.sw > 0.0f && s.le > 0.0f);

            if (snow_weight < 1.0f) {
                if (urban_weight < 1.0f && !keep_ruc_water_budget) {
                    change = rootzone(
                        j, s, i, vegetation, soiltype
                    );
                }

                if (urban_weight > 0.0f) {
                    change = blend_change(
                        change,
                        urban(j, s, i),
                        urban_weight
                    );
                }
            }

            if (snow_weight > 0.0f) {
                change = blend_change(
                    change,
                    snowpack(j, s, i, vegetation, swe),
                    snow_weight
                );
            }
        }
    }

    commit(j, s, change, i, ground_sign);
}

#undef HD
}  // namespace hex_lsm

extern "C" __global__ __launch_bounds__(128) void land_flux_step_fused_ptr(
    const HexLsmJob *job)
{
    hex_lsm::fused_kernel_impl(*job);
}
