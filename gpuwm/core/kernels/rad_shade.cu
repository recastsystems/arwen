// SPDX-License-Identifier: Apache-2.0
// Radiation shading of the hrrr_next suite: gpuwm's own code.
//   - shadows of tilted anvils by excess optical depth along the slanted ray
//   - terrain slope and aspect, sky view over 8 azimuths of 16 cells (Dozier and Frew 1990), horizon shadows over 32 cells;
//     level unobstructed ground keeps its sunrise and sunset exactly
//   - the coupling of the surface fluxes; the heating of the air stays RRTMG's
// The walk goes over the 8 neighbours of a square or a rotated latitude-longitude grid, in earth-centred coordinates.
// 32-bit throughout, no #include.

struct TerrainMesh {
    int nc;
    int solve;
    int edges;
    int edge_major;

    const float *x;
    const float *y;
    const float *z;

    const float *lat;
    const float *lon;

    const float *ter;

    const int *coc;
    const int *degree;

    __device__ int count(int i) const {
        return min(edges, max(0, degree[i]));
    }

    __device__ int neighbor(int i, int k) const {
        const size_t p = edge_major
            ? size_t(k) * nc + i
            : size_t(i) * edges + k;

        const int id = coc[p];

        // Validate the one-based ID before subtracting one.
        // Also protects against malformed negative entries.
        return id > 0 && id <= nc ? id - 1 : -1;
    }

    __device__ float3 pos(int i) const {
        return make_float3(x[i], y[i], z[i]);
    }
};

namespace terrain {

// ============================================================================
// FP32 vector operations.
// ============================================================================

__device__ inline float dot(float3 a, float3 b) {
    return fmaf(a.x, b.x,
           fmaf(a.y, b.y, a.z * b.z));
}

__device__ inline float3 sub(float3 a, float3 b) {
    return make_float3(
        a.x - b.x,
        a.y - b.y,
        a.z - b.z
    );
}

// ============================================================================
// Local ENU frame expressed in Earth-centered Earth-fixed coordinates.
//
// e = (-sin(lon), cos(lon), 0)
// n = (-sin(lat)*cos(lon), -sin(lat)*sin(lon), cos(lat))
// u = ( cos(lat)*cos(lon),  cos(lat)*sin(lon), sin(lat))
//
// __sinf and __cosf avoid the general-purpose argument-reduction fallback
// in CUDA math functions. All arguments here have bounded angular ranges.
// ============================================================================

struct Frame {
    float3 e;
    float3 n;
    float3 u;

    __device__ Frame(float lat, float lon) {
        const float sl = __sinf(lat);
        const float cl = __cosf(lat);
        const float so = __sinf(lon);
        const float co = __cosf(lon);

        e = make_float3(
            -so,
             co,
             0.0f
        );

        n = make_float3(
            -sl * co,
            -sl * so,
             cl
        );

        u = make_float3(
            cl * co,
            cl * so,
            sl
        );
    }

    // Convert a local horizontal ENU vector into ECEF.
    __device__ float3 dir(float a, float b) const {
        return make_float3(
            fmaf(a, e.x, b * n.x),
            fmaf(a, e.y, b * n.y),
            b * n.z
        );
    }
};

// ============================================================================
// Weighted least-squares gradient.
//
// Minimize:
//   sum_j w_j * (dh_j - gx*east_j - gy*north_j)^2
//
// Weight:
//   w_j = 1 / (east_j^2 + north_j^2)
//
// Normal equations:
//
//   [ A B ] [ gx ] = [ P ]
//   [ B C ] [ gy ]   [ Q ]
//
// Inverse squared distance weights give a dimensionless normal matrix,
// improve behavior on irregular meshes, and avoid large intermediate
// position products.
//
// Degenerate boundary stencils use a minimum-norm rank-one approximation.
// An isolated cell receives a flat gradient.
// ============================================================================

__device__ float2 fit(TerrainMesh m, int c, Frame f) {
    float A = 0.0f;
    float B = 0.0f;
    float C = 0.0f;
    float P = 0.0f;
    float Q = 0.0f;

    const float3 origin = m.pos(c);
    const int degree = m.count(c);

    for (int k = 0; k < degree; ++k) {
        const int j = m.neighbor(c, k);

        if (j < 0 || j == c) {
            continue;
        }

        const float3 d = sub(m.pos(j), origin);

        const float x = dot(d, f.e);
        const float y = dot(d, f.n);

        const float r2 = fmaf(x, x, y * y);

        // Ignore coincident or malformed sub-meter mesh positions.
        if (r2 < 1.0f) {
            continue;
        }

        const float w = 1.0f / r2;
        const float h = m.ter[j] - m.ter[c];

        A = fmaf(w * x, x, A);
        B = fmaf(w * x, y, B);
        C = fmaf(w * y, y, C);

        P = fmaf(w * x, h, P);
        Q = fmaf(w * y, h, Q);
    }

    const float det = fmaf(A, C, -B * B);
    const float tr = A + C;

    if (det > 1.0e-6f * tr * tr) {
        return make_float2(
            fmaf(C, P, -B * Q) / det,
            fmaf(A, Q, -B * P) / det
        );
    }

    if (tr > 0.0f) {
        return make_float2(P / tr, Q / tr);
    }

    return make_float2(0.0f, 0.0f);
}

// ============================================================================
// Greedy horizon traversal.
//
// Template specialization:
//   solar = false:
//       16-hop static horizon elevation angle in radians.
//
//   solar = true:
//       32-hop dynamic maximum horizon tangent.
//
// The ray is expressed in the original cell's tangent plane.
// Each candidate is projected relative to the original cell.
//
// Neighbor selection:
//   1. Require strictly positive along-ray progress.
//   2. Reject predominantly transverse steps.
//   3. Reward along-ray progress.
//   4. Penalize accumulated cross-track displacement.
//
// Strictly increasing along-ray distance prevents graph cycles.
// Cross-track correction reduces drift through irregular cells.
//
// Surface curvature:
//   apparent_height = terrain[j] - terrain[c] - s^2/(2*R)
//
// Here s is horizontal radial separation in the original tangent plane.
//
// Dynamic early exits:
//   - A blocker already produces zero transmittance.
//   - Even the global terrain ceiling cannot increase the result.
//
// ceiling_m must be an upper bound over all reachable terrain,
// including halo cells. A very large bound disables ceiling pruning.
// ============================================================================

template<bool solar>
__device__ float horizon(
    TerrainMesh m,
    int c,
    Frame f,
    float e,
    float n,
    float sun_tan,
    float ceiling_m
) {
    constexpr float drop = 0.5f / 6371229.0f;

    const float3 h = f.dir(e, n);
    const float3 side = f.dir(n, -e);
    const float3 origin = m.pos(c);

    const float z0 = m.ter[c];

    float along = 0.0f;
    float peak = -3.4028234e38f;
    float lateral_prev = 0.0f;

    int i = c;

    #pragma unroll 1
    for (int hop = 0; hop < (solar ? 32 : 16); ++hop) {
        int best = -1;

        const int degree = m.count(i);

        float score = -3.4028234e38f;
        float next = 0.0f;
        float lateral = 0.0f;

        for (int k = 0; k < degree; ++k) {
            const int j = m.neighbor(i, k);

            if (j < 0 || j == i) {
                continue;
            }

            const float3 d = sub(m.pos(j), origin);

            const float a = dot(d, h);
            const float b = dot(d, side);

            const float merit =
                (a - along) - 0.5f * fabsf(b);

            if (a > along &&
                a - along > 0.25f * fabsf(b - lateral_prev) &&
                merit > score) {

                best = j;
                next = a;
                lateral = b;
                score = merit;
            }
        }

        if (best < 0) {
            break;
        }

        i = best;
        along = next;
        lateral_prev = lateral;

        const float s2 = fmaf(
            along,
            along,
            lateral * lateral
        );

        const float s = sqrtf(s2);

        const float rise = fmaf(
            -drop,
            s2,
            m.ter[i] - z0
        );

        if (solar) {
            const float candidate =
                rise / fmaxf(s, 1.0f);

            peak = fmaxf(peak, candidate);

            // The smoothstep result is already saturated at zero.
            if (peak >= sun_tan + 0.015f) {
                break;
            }

            // Future radial distances are bounded below by 'along'.
            //
            // Ignoring curvature gives a conservative upper bound
            // on subsequent positive terrain tangents.
            //
            // Stop if the remaining terrain cannot change the
            // current penumbra result.
            const float limit = fmaxf(
                peak,
                sun_tan - 0.015f
            );

            if (limit >= 0.0f &&
                ceiling_m - z0 < along * limit) {
                break;
            }
        } else {
            const float candidate = atan2f(rise, s);

            peak = fmaxf(peak, candidate);
        }
    }

    // An unobstructed static horizon defaults to horizontal.
    // A missing dynamic blocker defaults to full transmission.
    return solar ? peak : fmaxf(0.0f, peak);
}

// ============================================================================
// STATIC KERNEL
//
// Launch once after terrain and mesh connectivity are available.
//
// Required outputs:
//   slope[c]  radians, [0, 1.30]
//   de[c]     dimensionless eastward terrain derivative
//   dn[c]     dimensionless northward terrain derivative
//   svf[c]    diffuse sky-view factor, [0.25, 1]
//
// Optional output:
//   aspect[c] clockwise from north, [-pi, pi]
//
// Flat terrain has conventionally assigned zero aspect.
// ============================================================================

__global__ void geometry(
    TerrainMesh m,
    float *slope,
    float *aspect,
    float *de,
    float *dn,
    float *svf
) {
    const int c =
        blockIdx.x * blockDim.x + threadIdx.x;

    if (c >= m.solve) {
        return;
    }

    const Frame f(m.lat[c], m.lon[c]);

    const float2 g = fit(m, c, f);

    // Normal = (-gx, -gy, 1) / sqrt(1 + gx^2 + gy^2)
    const float nu =
        1.0f / sqrtf(
            fmaf(g.x, g.x,
            fmaf(g.y, g.y, 1.0f))
        );

    const float beta = fminf(
        1.30f,
        acosf(fminf(1.0f, nu))
    );

    const float psi =
        (g.x == 0.0f && g.y == 0.0f)
        ? 0.0f
        : atan2f(-g.x * nu, -g.y * nu);

    slope[c] = beta;

    if (aspect) {
        aspect[c] = psi;
    }

    de[c] = g.x;
    dn[c] = g.y;

    // Dozier & Frew horizon integral.
    //
    // Eight evenly spaced compass azimuths:
    // N, NE, E, SE, S, SW, W, NW.

    float sum = 0.0f;

    const float cb = __cosf(beta);
    const float sb = __sinf(beta);

    #pragma unroll 1
    for (int k = 0; k < 8; ++k) {
        const float az =
            k * 0.7853981633974483f;

        const float H = horizon<false>(
            m,
            c,
            f,
            __sinf(az),
            __cosf(az),
            0.0f,
            0.0f
        );

        const float ch = __cosf(H);

        sum +=
            cb * ch * ch
            +
            sb * __cosf(az - psi)
            *
            (
                (1.5707963267948966f - H)
                - __sinf(H) * ch
            );
    }

    svf[c] = fminf(
        1.0f,
        fmaxf(0.25f, 0.125f * sum)
    );
}

// ============================================================================
// DYNAMIC KERNEL
//
// Solar input contract:
//
//   se[c]    eastward component of the solar unit vector
//   sn[c]    northward component of the solar unit vector
//   coszr[c] upward component of the same solar unit vector
//
// All components must describe the same radiation time.
//
//   se^2 + sn^2 + coszr^2 = 1
//
// Outputs:
//
//   factor[c] = direct-beam terrain slope incidence multiplier
//   shadow[c] = cast-shadow transmittance
//
// Direct radiation coupling:
//
//   direct_terrain = direct_horizontal * factor[c] * shadow[c]
//
// Nighttime and self-shadowed cells receive zero in both outputs.
// ============================================================================

__global__ void solar_step(
    TerrainMesh m,
    const float *de,
    const float *dn,
    const float *se,
    const float *sn,
    const float *coszr,
    float ceiling_m,
    float *factor,
    float *shadow
) {
    const int c =
        blockIdx.x * blockDim.x + threadIdx.x;

    if (c >= m.solve) {
        return;
    }

    const float u = fminf(coszr[c], 1.0f);
    const float e = se[c];
    const float n = sn[c];

    const float x = de[c];
    const float y = dn[c];

    // Dot product with the normalized terrain normal.
    //
    // cos_i = (-gx*sun_e - gy*sun_n + sun_u)
    //         / sqrt(1 + gx^2 + gy^2)

    const float ci = fmaxf(
        0.0f,
        fmaf(-x, e, fmaf(-y, n, u))
        /
        sqrtf(
            fmaf(x, x,
            fmaf(y, y, 1.0f))
        )
    );

    // Nighttime and terrain self-shadow.
    if (u <= 0.0f || ci <= 0.0f) {
        factor[c] = 0.0f;
        shadow[c] = 0.0f;
        return;
    }

    factor[c] = fminf(
        2.5f,
        ci / u
    );

    // Normalize the horizontal solar direction.
    const float q = fmaf(e, e, n * n);

    // At solar zenith the horizontal azimuth is undefined.
    // A vertical upward ray cannot intersect distant terrain.
    if (q <= 1.0e-20f) {
        shadow[c] = 1.0f;
        return;
    }

    const float inv = 1.0f / sqrtf(q);

    const float t =
        u / sqrtf(
            fmaxf(
                fmaf(-u, u, 1.0f),
                1.0e-5f
            )
        );

    const Frame f(m.lat[c], m.lon[c]);

    const float peak = horizon<true>(
        m,
        c,
        f,
        e * inv,
        n * inv,
        t,
        ceiling_m
    );

    // Cubic smoothstep:
    //
    // smoothstep(peak - delta, peak + delta, sun_tan)
    //
    // delta = 0.015 in tangent space.

    const float a = fminf(
        1.0f,
        fmaxf(
            0.0f,
            __fdiv_rn(((t - peak) + 0.015f), 0.030f)
        )
    );

    shadow[c] = a * a * (3.0f - 2.0f * a);
}

} // namespace terrain



struct AnvilArgs {
    int solve;
    int cells;
    int nz;
    int edges;
    int level_major;
    int edge_major;
    int max_hops;

    float julian;
    float xtime_min;
    float gmt;
    float radt_min;
    float declin;

    float ai;
    float bi;
    float g_eff;

    const float* x;
    const float* y;
    const float* z;

    const float* lat;
    const float* lon;

    const int* coc;
    const int* degree;

    const float* zgrid;
    const float* rho;

    const float* qc;
    const float* qi;
    const float* qs;
    const float* qg;

    const float* re_c;
    const float* re_i;

    float* tau;
    float* trans;
    float* mask;
};

namespace {

/* ============================================================
 * FP32 Cartesian geometry
 * ============================================================ */

__device__ inline float dot3(
    float3 a,
    float3 b)
{
    return fmaf(
        a.x, b.x,
        fmaf(a.y, b.y, a.z * b.z)
    );
}

/*
 * Subtract ECEF coordinates before taking the dot product.
 * This avoids subtracting two large projected Earth-radius
 * coordinates after rounding.
 */

__device__ inline float3 delta(
    const AnvilArgs& a,
    int i,
    int j)
{
    return make_float3(
        a.x[i] - a.x[j],
        a.y[i] - a.y[j],
        a.z[i] - a.z[j]
    );
}

/* ============================================================
 * RRFS solar geometry
 *
 * Matches radiation_rrfs.py solar_geometry conventions:
 *
 *   equation-of-time day offset = 1
 *   second harmonic sine coefficient = 0.04089f
 *   radiation interval midpoint
 *
 * Incoming mesh latitude and longitude are radians.
 *
 * CUDA FP32 trigonometric intrinsics avoid FP64 slow-path
 * argument reduction in the generated device code.
 * ============================================================ */

__device__ inline float solar(
    const AnvilArgs& a,
    int c,
    float3& h)
{
    const float rad = 0.017453292519943295f;

    const float d =
        __fdiv_rn(6.283185307179586f *
        (a.julian - 1.f), 365.f);

    const float eq =
        229.18f *
        (
            0.000075f
            + 0.001868f * __cosf(d)
            - 0.032077f * __sinf(d)
            - 0.014615f * __cosf(2.f * d)
            - 0.04089f  * __sinf(2.f * d)
        );

    const float t =
        fmodf(
            a.xtime_min + 0.5f * a.radt_min,
            1440.f
        ) + eq;

    const float local =
        a.gmt +
        __fdiv_rn(t, 60.f) +
        __fdiv_rn(__fdiv_rn(a.lon[c], rad), 15.f);

    const float ha =
        15.f * (local - 12.f) * rad;

    const float sl = __sinf(a.lat[c]);
    const float cl = __cosf(a.lat[c]);

    const float so = __sinf(a.lon[c]);
    const float co = __cosf(a.lon[c]);

    const float sd = __sinf(a.declin);
    const float cd = __cosf(a.declin);

    /*
     * Local east, north, up solar components.
     */

    const float e =
        -cd * __sinf(ha);

    const float n =
        cl * sd -
        sl * cd * __cosf(ha);

    const float u =
        fminf(
            1.f,
            sl * sd +
            cl * cd * __cosf(ha)
        );

    const float length =
        sqrtf(e * e + n * n);

    /*
     * Nighttime, very low sun, or effectively vertical sun.
     * A vertical ray cannot intersect an off-column cloud
     * under the horizontal-hop approximation.
     */

    if (!(u > 0.02f && length > 1.e-6f)) {
        return 0.f;
    }

    /*
     * Local ENU basis in ECEF:
     *
     * East  = (-so,       co,       0)
     * North = (-sl*co,   -sl*so,    cl)
     * Up    = ( cl*co,    cl*so,    sl)
     *
     * ECEF tangent T = e East + n North.
     */

    const float3 T = make_float3(
        -so * e - sl * co * n,
         co * e - sl * so * n,
         cl * n
    );

    /*
     * Full ECEF solar direction.
     */

    const float3 sun = make_float3(
        T.x + u * cl * co,
        T.y + u * cl * so,
        T.z + u * sl
    );

    /*
     * Horizontal unit tangent toward the sun.
     * Construct directly from ENU horizontal components
     * to preserve precision near solar zenith.
     */

    h = make_float3(
        T.x / length,
        T.y / length,
        T.z / length
    );

    /*
     * Normalize the ECEF solar vector's zenith component
     * against residual FP32 trigonometric rounding.
     */

    return u / sqrtf(dot3(sun, sun));
}

/* ============================================================
 * Visible cloud extinction
 * ============================================================ */

__device__ inline float radius(
    const float* r,
    int i,
    float fallback)
{
    return r && r[i] > 0.f && isfinite(r[i])
        ? r[i]
        : fallback;
}

/*
 * Returns volume extinction beta_ext in m^-1.
 *
 * Liquid:
 *     1.5 rho qc / (rho_water re_c)
 *
 * Ice:
 *     rho qi (ai + bi / re_i)
 *
 * Snow:
 *     20 rho qs
 *
 * Graupel:
 *     5 rho qg
 */

__device__ inline float extinction(
    const AnvilArgs& a,
    int i)
{
    const float qc = fmaxf(a.qc[i], 0.f);
    const float qi = fmaxf(a.qi[i], 0.f);

    float b =
        20.f * fmaxf(a.qs[i], 0.f) +
         5.f * (a.qg ? fmaxf(a.qg[i], 0.f) : 0.f);

    /*
     * Avoid effective-radius reads and divisions in
     * condensate-free layers.
     */

    if (qc > 0.f) {
        const float rc =
            radius(a.re_c, i, 10.e-6f);

        b += 1.5f * qc / (1000.f * rc);
    }

    if (qi > 0.f) {
        const float ri =
            radius(a.re_i, i, 30.e-6f);

        b += qi *
            fmaxf(0.f, a.ai + a.bi / ri);
    }

    return fmaxf(a.rho[i], 0.f) * b;
}

/* ============================================================
 * Unstructured horizontal ray marcher
 *
 * One thread per target surface cell.
 *
 * Marching distance:
 *
 *   s = dot(P_current - P_origin, h)
 *
 * Ray altitude:
 *
 *   z = z0 + s * mu / sqrt(1 - mu^2)
 *
 * Slant segment length inside a layer:
 *
 *   ds = intersected_vertical_thickness / mu
 *
 * The first horizontal segment belongs to the target cell
 * and is excluded from the off-column optical depth.
 * ============================================================ */

__device__ inline float march(
    const AnvilArgs& a,
    int c, float* ref)
{
    float3 h;

    const float mu = solar(a, c, h);

    if (!(mu > 0.02f)) {
        return 0.f;
    }

    const float slope =
        mu / sqrtf(
            fmaxf(1.f - mu * mu, 1.e-4f)
        );

    /*
     * Common vertical stride for profiles and interfaces.
     * Their cell-major base offsets differ by one level.
     */

    const int stride =
        a.level_major ? a.cells : 1;

    const float z0 =
        a.zgrid[
            a.level_major
                ? c
                : c * (a.nz + 1)
        ];

    float s = 0.f;
    float s_prev = 0.f;
    float lo = z0;
    float tau = 0.f;
    float enter = z0, leave = z0;

    int cur = c;

    for (int hop = 0; hop < a.max_hops; ++hop) {

        const int base =
            a.level_major
                ? cur
                : cur * (a.nz + 1);

        const float top =
            a.zgrid[base + a.nz * stride];

        /*
         * Stop once the ray reaches the current model top.
         */

        if (lo >= top) {
            break;
        }

        int next = -1;

        float best = -1.f;
        float end = s;

        const int count =
            min(a.edges, a.degree[cur]);

        /* ----------------------------------------------------
         * Select the most sunward valid neighbor.
         *
         * Alignment is normalized by neighbor spacing so that
         * variable-resolution cells do not preferentially
         * select the longest edge.
         * ---------------------------------------------------- */

        for (int j = 0; j < count; ++j) {

            const int connection =
                a.edge_major
                    ? j * a.cells + cur
                    : cur * a.edges + j;

            const int id = a.coc[connection];

            /*
             * Validate before subtracting one.
             * This also avoids signed overflow for malformed
             * negative connectivity values.
             */

            if (id <= 0 || id > a.cells) {
                continue;
            }

            const int nb = id - 1;

            /*
             * Absolute projected distance from the origin.
             */

            const float sn =
                dot3(delta(a, nb, c), h);

            /*
             * Strict monotonicity prevents graph cycles,
             * backward hops, and degenerate zero-length hops.
             */

            if (!(sn > s + 1.f)) {
                continue;
            }

            const float3 step =
                delta(a, nb, cur);

            const float score =
                dot3(step, h) /
                sqrtf(dot3(step, step));

            /*
             * Stable cell-ID tie breaking.
             */

            if (score > best ||
                (score == best && nb < next)) {

                best = score;
                next = nb;
                end = sn;
            }
        }

        /*
         * Domain-boundary terminal off-column handling: if hop >= 1 and cur has
         * no further sunward neighbor, integrate cur across its own projected width
         * (s - s_prev) before stopping. Interior cells (next >= 0) are untouched.
         */
        bool terminal_edge = false;
        if (next < 0) {
            if (hop > 0 && (s - s_prev) > 1.f) {
                end = s + (s - s_prev);
                terminal_edge = true;
            } else {
                break;
            }
        }

        const float hi =
            fmaf(end, slope, z0);
        if (!hop) enter = hi;
        else leave = fminf(hi, top);

        /* ----------------------------------------------------
         * Accumulate only off-column contributions.
         *
         * hop == 0 is the target column already handled by
         * the local two-stream radiation calculation.
         * ---------------------------------------------------- */

        if (hop && hi > a.zgrid[base]) {

            /*
             * Binary search for the first layer whose upper
             * interface lies strictly above the ray's lower
             * altitude.
             *
             * At nz = 59 this requires at most six iterations.
             */

            int l = 0;
            int r = a.nz;

            while (l < r) {

                const int m =
                    l + (r - l) / 2;

                const float interface_height =
                    a.zgrid[
                        base + (m + 1) * stride
                    ];

                if (interface_height <= lo) {
                    l = m + 1;
                } else {
                    r = m;
                }
            }

            /*
             * Profile base uses nz rather than nz + 1.
             */

            const int p =
                a.level_major
                    ? cur
                    : cur * a.nz;

            float bottom =
                a.zgrid[base + l * stride];

            /*
             * Visit intersected layers only.
             */

            for (int k = l;
                 k < a.nz && bottom < hi;
                 ++k) {

                const float upper =
                    a.zgrid[
                        base + (k + 1) * stride
                    ];

                const float dz =
                    fminf(hi, upper) -
                    fmaxf(lo, bottom);

                if (dz > 0.f) {

                    const int i =
                        p + k * stride;

                    const float beta =
                        extinction(a, i);

                    const float ds =
                        dz / mu;

                    tau = fmaf(beta, ds, tau);
                }

                bottom = upper;
            }
        }

        /*
         * Preserve the full diagnostic optical depth.
         * Exponential saturation is applied only when
         * computing the final beam transmittance.
         */

        if (terminal_edge || hi >= top) {
            break;
        }

        cur = next;
        s_prev = s;
        s = end;
        lo = hi;
    }

    // D01 Patch A: Same height interval and optics, with the target profile repeated.
    if (ref && tau > 0.f) {
        const int z = a.level_major ? c : c * (a.nz + 1);
        const int p = a.level_major ? c : c * a.nz;
        for (int k = 0; k < a.nz; ++k) {
            const float bot = a.zgrid[z + k * stride];
            if (bot >= leave) break;
            const float dz = fminf(leave, a.zgrid[z + (k + 1) * stride])
                           - fmaxf(enter, bot);
            if (dz > 0.f)
                *ref = fmaf(extinction(a, p + k * stride), dz / mu, *ref);
        }
    }
    return tau;
}

} // anonymous namespace



extern "C" __global__ void rad_solar_enu_kernel(
    int nc,
    float julian,
    float xtime_min,
    float gmt,
    float radt_min,
    float declin,
    const float* lat_rad,
    const float* lon_rad,
    float* sun_e,
    float* sun_n,
    float* coszr)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nc) return;

    const float rad = 0.017453292519943295f;
    const float d = __fdiv_rn(6.283185307179586f * (julian - 1.0f), 365.0f);
    const float eq = 229.18f * (
        0.000075f
        + 0.001868f * __cosf(d)
        - 0.032077f * __sinf(d)
        - 0.014615f * __cosf(2.0f * d)
        - 0.04089f  * __sinf(2.0f * d)
    );
    const float xt = fmodf(xtime_min + 0.5f * radt_min, 1440.0f) + eq;
    const float lon_deg = __fdiv_rn(lon_rad[c], rad);
    const float local_hr = gmt + __fdiv_rn(xt, 60.0f) + __fdiv_rn(lon_deg, 15.0f);
    float ha = 15.0f * (local_hr - 12.0f) * rad;
    // Wrap hour angle into [-pi, pi] for __sinf/__cosf accuracy
    const float two_pi = 6.283185307179586f;
    ha = ha - two_pi * floorf(__fdiv_rn(ha + 3.141592653589793f, two_pi));

    const float lat = lat_rad[c];
    const float sl = __sinf(lat);
    const float cl = __cosf(lat);
    const float sd = __sinf(declin);
    const float cd = __cosf(declin);
    const float sh = __sinf(ha);
    const float ch = __cosf(ha);

    const float se = -cd * sh;
    const float sn = fmaf(cl, sd, -sl * cd * ch);
    const float su = fmaf(sl, sd,  cl * cd * ch);

    if (sun_e) sun_e[c] = se;
    if (sun_n) sun_n[c] = sn;
    if (coszr) coszr[c] = fminf(1.0f, fmaxf(-1.0f, su));
}



// ============================================================================
// Structured 2D 8-neighbour (Moore) connectivity + ECEF coordinate builder.
// Works on square grids (ny, nx) and rotated latitude-longitude grids (jm, im).
// ============================================================================
extern "C" __global__ void rad_shade_build_rect_grid_kernel(
    int ny,
    int nx,
    const float* __restrict__ lat_deg,
    const float* __restrict__ lon_deg,
    float* __restrict__ lat_rad,
    float* __restrict__ lon_rad,
    float* __restrict__ x_ecef,
    float* __restrict__ y_ecef,
    float* __restrict__ z_ecef,
    int* __restrict__ coc,
    int* __restrict__ degree)
{
    const int n = ny * nx;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n) return;

    const float deg2rad = 0.017453292519943295f;
    const float r_earth = 6371229.0f;
    const float lat = lat_deg[c] * deg2rad;
    const float lon = lon_deg[c] * deg2rad;
    lat_rad[c] = lat;
    lon_rad[c] = lon;

    const float cl = __cosf(lat);
    const float sl = __sinf(lat);
    const float co = __cosf(lon);
    const float so = __sinf(lon);
    x_ecef[c] = r_earth * cl * co;
    y_ecef[c] = r_earth * cl * so;
    z_ecef[c] = r_earth * sl;

    const int j = c / nx;
    const int i = c - j * nx;
    const int dj[8] = { 0,  1,  1,  1,  0, -1, -1, -1};
    const int di[8] = { 1,  1,  0, -1, -1, -1,  0,  1};
    int cnt = 0;
    const size_t base = size_t(c) * 8u;
    for (int k = 0; k < 8; ++k) {
        const int nj = j + dj[k];
        const int ni = i + di[k];
        if (nj >= 0 && nj < ny && ni >= 0 && ni < nx) {
            coc[base + size_t(cnt)] = nj * nx + ni + 1;  // 1-based ID
            ++cnt;
        }
    }
    for (int k = cnt; k < 8; ++k) {
        coc[base + size_t(k)] = 0;
    }
    degree[c] = cnt;
}

// ============================================================================
// Flat-arg NVRTC wrappers for terrain geometry, terrain solar, anvil shadows
// ============================================================================
extern "C" __global__ void rad_shade_terrain_geometry_kernel(
    int nc,
    int solve,
    int edges,
    int edge_major,
    const float* __restrict__ x,
    const float* __restrict__ y,
    const float* __restrict__ z,
    const float* __restrict__ lat,
    const float* __restrict__ lon,
    const float* __restrict__ ter,
    const int* __restrict__ coc,
    const int* __restrict__ degree,
    float* __restrict__ slope_rad,
    float* __restrict__ aspect_rad,
    float* __restrict__ dh_de,
    float* __restrict__ dh_dn,
    float* __restrict__ topo_svf)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= solve) return;

    TerrainMesh m;
    m.nc = nc;
    m.solve = solve;
    m.edges = edges;
    m.edge_major = edge_major;
    m.x = x; m.y = y; m.z = z;
    m.lat = lat; m.lon = lon;
    m.ter = ter;
    m.coc = coc; m.degree = degree;

    const terrain::Frame f(m.lat[c], m.lon[c]);
    const float2 g = terrain::fit(m, c, f);
    const float nu = 1.0f / sqrtf(fmaf(g.x, g.x, fmaf(g.y, g.y, 1.0f)));
    const float beta = fminf(1.30f, acosf(fminf(1.0f, nu)));
    const float psi = (g.x == 0.0f && g.y == 0.0f) ? 0.0f : atan2f(-g.x * nu, -g.y * nu);

    slope_rad[c] = beta;
    if (aspect_rad) aspect_rad[c] = psi;
    dh_de[c] = g.x;
    dh_dn[c] = g.y;

    float sum = 0.0f;
    const float cb = __cosf(beta);
    const float sb = __sinf(beta);
    #pragma unroll 1
    for (int k = 0; k < 8; ++k) {
        const float az = k * 0.7853981633974483f;
        const float H = terrain::horizon<false>(m, c, f, __sinf(az), __cosf(az), 0.0f, 0.0f);
        const float ch = __cosf(H);
        sum += cb * ch * ch + sb * __cosf(az - psi) * ((1.5707963267948966f - H) - __sinf(H) * ch);
    }
    topo_svf[c] = fminf(1.0f, fmaxf(0.25f, 0.125f * sum));
}

extern "C" __global__ void rad_shade_terrain_solar_kernel(
    int nc,
    int solve,
    int edges,
    int edge_major,
    const float* __restrict__ x,
    const float* __restrict__ y,
    const float* __restrict__ z,
    const float* __restrict__ lat,
    const float* __restrict__ lon,
    const float* __restrict__ ter,
    const int* __restrict__ coc,
    const int* __restrict__ degree,
    const float* __restrict__ dh_de,
    const float* __restrict__ dh_dn,
    const float* __restrict__ se,
    const float* __restrict__ sn,
    const float* __restrict__ coszr,
    float ceiling_m,
    float* __restrict__ factor,
    float* __restrict__ shadow)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= solve) return;

    TerrainMesh m;
    m.nc = nc;
    m.solve = solve;
    m.edges = edges;
    m.edge_major = edge_major;
    m.x = x; m.y = y; m.z = z;
    m.lat = lat; m.lon = lon;
    m.ter = ter;
    m.coc = coc; m.degree = degree;

    const float u = fminf(coszr[c], 1.0f);
    const float e = se[c];
    const float n = sn[c];
    const float gx = dh_de[c];
    const float gy = dh_dn[c];

    if (gx == 0.0f && gy == 0.0f) {
        if (u <= 0.0f) {
            factor[c] = 0.0f;
            shadow[c] = 0.0f;
            return;
        }
        factor[c] = 1.0f;
    } else {
        const float ci = fmaxf(
            0.0f,
            fmaf(-gx, e, fmaf(-gy, n, u)) / sqrtf(fmaf(gx, gx, fmaf(gy, gy, 1.0f)))
        );
        if (u <= 0.0f || ci <= 0.0f) {
            factor[c] = 0.0f;
            shadow[c] = 0.0f;
            return;
        }
        factor[c] = fminf(2.5f, ci / u);
    }

    const float q = fmaf(e, e, n * n);
    if (q <= 1.0e-20f) {
        shadow[c] = 1.0f;
        return;
    }
    const float inv = 1.0f / sqrtf(q);
    const float t = u / sqrtf(fmaxf(fmaf(-u, u, 1.0f), 1.0e-5f));
    const terrain::Frame f(m.lat[c], m.lon[c]);
    const float peak = terrain::horizon<true>(m, c, f, e * inv, n * inv, t, ceiling_m);
    // Genuinely unobstructed horizon (no reachable terrain rises above local plane,
    // peak <= 0.0f) on flat ground (gx == 0 && gy == 0) keeps exact 1.0f transmittance
    // even at grazing sunrise/sunset (coszr < 0.015). Any mountain blocker has peak > 0.
    if (peak <= 0.0f && gx == 0.0f && gy == 0.0f) {
        shadow[c] = 1.0f;
        return;
    }
    const float a = fminf(1.0f, fmaxf(0.0f, __fdiv_rn(((t - peak) + 0.015f), 0.030f)));
    shadow[c] = a * a * (3.0f - 2.0f * a);
}

extern "C" __global__ void rad_shade_anvil_shadows_kernel(
    int solve,
    int cells,
    int nz,
    int edges,
    int level_major,
    int edge_major,
    int max_hops,
    float julian,
    float xtime_min,
    float gmt,
    float radt_min,
    float declin,
    float ai,
    float bi,
    float g_eff,
    const float* __restrict__ x,
    const float* __restrict__ y,
    const float* __restrict__ z,
    const float* __restrict__ lat,
    const float* __restrict__ lon,
    const int* __restrict__ coc,
    const int* __restrict__ degree,
    const float* __restrict__ zgrid,
    const float* __restrict__ rho,
    const float* __restrict__ qc,
    const float* __restrict__ qi,
    const float* __restrict__ qs,
    const float* __restrict__ qg,
    const float* __restrict__ re_c,
    const float* __restrict__ re_i,
    float* __restrict__ tau_out,
    float* __restrict__ trans_out,
    float* __restrict__ extra_out)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= solve) return;

    AnvilArgs a;
    a.solve = solve;
    a.cells = cells;
    a.nz = nz;
    a.edges = edges;
    a.level_major = level_major;
    a.edge_major = edge_major;
    a.max_hops = max_hops;
    a.julian = julian;
    a.xtime_min = xtime_min;
    a.gmt = gmt;
    a.radt_min = radt_min;
    a.declin = declin;
    a.ai = ai;
    a.bi = bi;
    a.g_eff = g_eff;
    a.x = x; a.y = y; a.z = z;
    a.lat = lat; a.lon = lon;
    a.coc = coc; a.degree = degree;
    a.zgrid = zgrid; a.rho = rho;
    a.qc = qc; a.qi = qi; a.qs = qs; a.qg = qg;
    a.re_c = re_c; a.re_i = re_i;
    a.tau = tau_out; a.trans = trans_out; a.mask = nullptr;

    float ref = 0.0f;
    const float tau = march(a, c, extra_out ? &ref : nullptr);
    if (extra_out) {
        const float excess = fmaxf(0.0f, tau - ref);
        extra_out[c] = expf(-fminf(excess * (1.0f - a.g_eff), 25.0f));
    }
    const float tr = expf(-fminf(tau * (1.0f - a.g_eff), 25.0f));
    if (tau_out) tau_out[c] = tau;
    if (trans_out) trans_out[c] = tr;
}

// ============================================================================
// The surface shortwave and longwave coupling; level ground without cloud keeps its words.
// Air heating rates are NEVER touched.
// ============================================================================
__device__ inline bool rad_valid_val(float v, float lo, float hi) {
    return isfinite(v) && v >= lo && v <= hi;
}

__device__ inline float rad_safe_val(float candidate, float orig, float lo, float hi) {
    if (rad_valid_val(candidate, lo, hi)) {
        return candidate;
    }
    if (rad_valid_val(orig, lo, hi)) {
        return orig;
    }
    return 0.0f;
}

extern "C" __global__ void rad_shade_hybrid_couple_sw_kernel(
    int n,
    const float* __restrict__ anvil_extra,
    const float* __restrict__ topo_shadow,
    const float* __restrict__ topo_slope_factor,
    const float* __restrict__ topo_svf,
    const float* __restrict__ albedo,
    const float* __restrict__ swddir_in,
    const float* __restrict__ swddif_in,
    const float* __restrict__ swdown_in,
    const float* __restrict__ gsw_in,
    const float* __restrict__ swdnb_in,
    const float* __restrict__ swupb_in,
    float* __restrict__ swddir_out,
    float* __restrict__ swddif_out,
    float* __restrict__ swdown_out,
    float* __restrict__ gsw_out,
    float* __restrict__ swdnb_out,
    float* __restrict__ swupb_out)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n) return;

    const float anv = anvil_extra ? anvil_extra[c] : 1.0f;
    const float tsh = topo_shadow ? topo_shadow[c] : 1.0f;
    const float tsl = topo_slope_factor ? topo_slope_factor[c] : 1.0f;
    const float svf = topo_svf ? topo_svf[c] : 1.0f;

    const float dir_mod = isfinite(anv * tsh * tsl) ? fminf(2.5f, fmaxf(0.0f, anv * tsh * tsl)) : 1.0f;
    const float dif_mod = isfinite(svf) ? fminf(1.0f, fmaxf(0.2f, svf)) : 1.0f;

    const float dir0 = swddir_in[c];
    const float dif0 = swddif_in[c];
    const float sdn0 = swdown_in[c];
    const float gsw0 = gsw_in ? gsw_in[c] : 0.0f;

    // Exact 0-ULP flat-cloudless and nighttime passthrough for valid finite inputs;
    // invalid (negative or non-finite) inputs are sanitized to 0.0f.
    if ((dir_mod == 1.0f && dif_mod == 1.0f) || (rad_valid_val(dir0, 0.0f, 3500.0f) && dir0 == 0.0f && rad_valid_val(dif0, 0.0f, 3500.0f) && dif0 == 0.0f)) {
        swddir_out[c] = rad_valid_val(dir0, 0.0f, 3500.0f) ? dir0 : 0.0f;
        swddif_out[c] = rad_valid_val(dif0, 0.0f, 3500.0f) ? dif0 : 0.0f;
        swdown_out[c] = rad_valid_val(sdn0, 0.0f, 3500.0f) ? sdn0 : 0.0f;
        if (gsw_out && gsw_in) gsw_out[c] = rad_valid_val(gsw0, 0.0f, 3500.0f) ? gsw0 : 0.0f;
        if (swdnb_out && swdnb_in) swdnb_out[c] = rad_valid_val(swdnb_in[c], 0.0f, 3500.0f) ? swdnb_in[c] : 0.0f;
        if (swupb_out && swupb_in) swupb_out[c] = rad_valid_val(swupb_in[c], 0.0f, 3500.0f) ? swupb_in[c] : 0.0f;
        return;
    }

    const float alb = isfinite(albedo[c]) ? fminf(1.0f, fmaxf(0.0f, albedo[c])) : 0.0f;
    const float dir_c = rad_valid_val(dir0, 0.0f, 3500.0f) ? dir0 : 0.0f;
    const float dif_c = rad_valid_val(dif0, 0.0f, 3500.0f) ? dif0 : 0.0f;
    const float beam = dir_c * dir_mod;
    const float sky = dif_c * dif_mod;
    const float dn = beam + sky;
    const float up = dn * alb;
    const float gsw_new = dn - up;

    swddir_out[c] = rad_safe_val(beam, dir0, 0.0f, 3500.0f);
    swddif_out[c] = rad_safe_val(sky, dif0, 0.0f, 3500.0f);
    swdown_out[c] = rad_safe_val(dn, sdn0, 0.0f, 3500.0f);
    if (gsw_out && gsw_in) {
        gsw_out[c] = rad_safe_val(gsw_new, gsw0, 0.0f, 3500.0f);
    }
    if (swdnb_out && swdnb_in) {
        swdnb_out[c] = rad_safe_val(dn, swdnb_in[c], 0.0f, 3500.0f);
    }
    if (swupb_out && swupb_in) {
        swupb_out[c] = rad_safe_val(up, swupb_in[c], 0.0f, 3500.0f);
    }
}

extern "C" __global__ void rad_shade_hybrid_couple_lw_kernel(
    int n,
    const float* __restrict__ topo_svf,
    const float* __restrict__ emiss,
    const float* __restrict__ tsk,
    const float* __restrict__ glw_in,
    const float* __restrict__ lwdnb_in,
    float* __restrict__ glw_out,
    float* __restrict__ lwdnb_out)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n) return;

    const float svf_raw = topo_svf ? topo_svf[c] : 1.0f;
    const float svf = isfinite(svf_raw) ? fminf(1.0f, fmaxf(0.2f, svf_raw)) : 1.0f;
    const float glw0 = glw_in[c];

    // Exact 0-ULP flat-ground passthrough for valid finite inputs; invalid sanitized to 0.0f.
    if (svf >= 1.0f) {
        glw_out[c] = rad_valid_val(glw0, 0.0f, 1200.0f) ? glw0 : 0.0f;
        if (lwdnb_out && lwdnb_in) {
            lwdnb_out[c] = rad_valid_val(lwdnb_in[c], 0.0f, 1200.0f) ? lwdnb_in[c] : 0.0f;
        }
        return;
    }

    const float eps = isfinite(emiss[c]) ? fminf(1.0f, fmaxf(0.70f, emiss[c])) : 0.96f;
    const float t = isfinite(tsk[c]) ? fmaxf(0.0f, tsk[c]) : 0.0f;
    const float t2 = t * t;
    const float ter_lw = eps * 5.6703744e-8f * (t2 * t2);
    const float den = svf + (1.0f - svf) * eps;
    const float base_raw = lwdnb_in ? lwdnb_in[c] : glw0;
    const float base_lw = rad_valid_val(base_raw, 0.0f, 1200.0f) ? base_raw : 0.0f;
    const float dn = (svf * base_lw + (1.0f - svf) * ter_lw) / den;

    glw_out[c] = rad_safe_val(dn, glw0, 0.0f, 1200.0f);
    if (lwdnb_out && lwdnb_in) {
        lwdnb_out[c] = rad_safe_val(dn, lwdnb_in[c], 0.0f, 1200.0f);
    }
}
